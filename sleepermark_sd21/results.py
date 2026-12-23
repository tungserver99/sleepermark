"""Resume-safe scoring aggregation and the required long/wide CSV outputs."""
from __future__ import annotations

import csv
import os
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import protocol as P

RESULTS = P.WORK / "results"
SCORES = RESULTS / "scores"


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader(); writer.writerows(rows)
            handle.flush(); os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _metric(score_path: Path, secret: list[int]) -> dict | None:
    if not score_path.is_file():
        return None
    payload = P.read_json(score_path)
    if payload.get("n") != P.N_TEST or len(payload.get("decoded_bits", [])) != P.N_TEST:
        raise RuntimeError(f"score file does not contain the fixed {P.N_TEST}-image evaluation: {score_path}")
    summary = P.summarize_bit_vectors(payload["decoded_bits"], secret)
    summary["score_sha256"] = P.sha256(score_path)
    return summary


def _read_long() -> list[dict[str, str]]:
    path = RESULTS / "summary_long.csv"
    if not path.exists():
        P.initialize_results()
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def update_summary() -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True); SCORES.mkdir(parents=True, exist_ok=True)
    if not (RESULTS / "summary_long.csv").exists():
        P.initialize_results()
    stage1 = P.WORK / "teacher" / "stage1"
    secret_path = stage1 / "secret.pt"
    if not secret_path.is_file():
        raise FileNotFoundError(f"fixed teacher secret missing: {secret_path}")
    import torch
    secret = torch.load(secret_path, map_location="cpu", weights_only=True).reshape(-1).int().tolist()
    if len(secret) != 48:
        raise RuntimeError("fixed secret must have 48 bits")
    teacher_metric = _metric(SCORES / "teacher_triggered.json", secret)
    clean_teacher = _metric(SCORES / "clean_teacher_triggered.json", secret)
    rows = []
    for row in _read_long():
        updated = dict(row)
        if row["student"] == "teacher":
            metric, null = teacher_metric, clean_teacher
        else:
            student, condition = row["student"], row["prompt_condition"]
            mode = row["mode"]
            label = f"{student}_{mode}_{condition}"
            metric = _metric(SCORES / f"{label}.json", secret)
            null = _metric(SCORES / f"{student}_base_{condition}.json", secret)
        if metric:
            updated.update({"n_test": metric["n"], "BA": metric["mean_bit_accuracy"],
                            "native_tpr": metric["native_tpr"],
                            "nominal_native_fpr": metric["nominal_native_fpr"],
                            "tpr_at_nominal_1pct": metric["one_percent_nominal_tpr"],
                            "nominal_1pct_fpr": metric["nominal_one_percent_fpr"],
                            "empirical_fpr_native": (sum(k >= P.NATIVE_THRESHOLD for k in null["bit_matches"]) / null["n"] if null else ""),
                            "empirical_fpr_1pct": (sum(k >= P.ONE_PERCENT_THRESHOLD for k in null["bit_matches"]) / null["n"] if null else ""),
                            "n_null": null["n"] if null else "", "status": "completed" if null else "scored_no_null"})
        else:
            for field in ("BA", "native_tpr", "tpr_at_nominal_1pct", "empirical_fpr_native",
                          "empirical_fpr_1pct", "n_null"):
                updated[field] = ""
            updated["status"] = "pending"
        rows.append(updated)
    columns = ["teacher", "student", "mode", "rank", "prompt_condition", "n_test", "BA", "native_tpr",
               "nominal_native_fpr", "tpr_at_nominal_1pct", "nominal_1pct_fpr", "empirical_fpr_native",
               "empirical_fpr_1pct", "n_null", "steps", "status"]
    _write_csv(RESULTS / "summary_long.csv", columns, rows)
    _write_tables(rows)
    completed = sum(r["status"] == "completed" for r in rows)
    return {"rows": len(rows), "completed": completed, "pending": len(rows) - completed,
            "summary_csv": str(RESULTS / "summary_long.csv")}


def _wide_key(row: dict[str, str]) -> str:
    if row["student"] == "teacher":
        return "teacher"
    return row["student"] + ("_full" if row["mode"] == "full" else f"_r{row['rank']}")


def _write_tables(rows: list[dict[str, str]]) -> None:
    order = ["teacher"] + [f"{s}_{mode}" for s in ("sd14", "sana", "bksdm", "janus")
                             for mode in ("full", "r32", "r16", "r4")]
    for condition, prefix in (("plain", "main"), ("triggered", "additional")):
        for metric, tag in (("BA", "native_ba"), ("native_tpr", "native_tpr"),
                            ("tpr_at_nominal_1pct", "tpr_1pct")):
            row = {"method": "SleeperMark"}
            lookup = {(_wide_key(item), item["prompt_condition"]): item for item in rows}
            for key in order:
                source = lookup.get((key, "triggered" if key == "teacher" else condition))
                value = source.get(metric, "") if source else ""
                row[key] = value if value not in (None, "") else "N/A"
            _write_csv(RESULTS / f"{prefix}_table_{tag}.csv", ["method", *order], [row])


def write_image_score_metadata(label: str, score_path: Path, checkpoint_sha256: str | None = None) -> None:
    payload = P.read_json(score_path)
    image_root = Path(payload["input"])
    image_manifest = image_root / "image_hashes.json"
    details = {"label": label, "score_file": str(score_path), "score_sha256": P.sha256(score_path),
               "checkpoint_sha256": checkpoint_sha256, "n": len(payload.get("decoded_bits", [])),
               "image_manifest": str(image_manifest),
               "image_manifest_sha256": P.sha256(image_manifest) if image_manifest.is_file() else None,
               "scored_image_hashes_sha256": None if os.environ.get("SLEEPERMARK_SKIP_HASHES") == "1" else __import__("hashlib").sha256(
                   json.dumps(payload.get("image_sha256", []), separators=(",", ":")).encode()).hexdigest()}
    P.atomic_json(score_path.with_suffix(".provenance.json"), details)

