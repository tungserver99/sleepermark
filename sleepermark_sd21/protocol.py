"""Immutable experiment protocol and CPU-only benchmark logic for SleeperMark SD2.1.

The training implementations remain in ``sources/``.  This module owns the
adaptation protocol, provenance, integrity checks, and metric aggregation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
SOURCES = ROOT / "vendor"
WORK = Path(os.environ.get("SLEEPERMARK_WORK", ROOT / "work")).resolve()
PROMPTS = SOURCES / "baseline" / "benchmark" / "shared" / "data" / "prompts.json"
PROMPTS_SHA256 = "5cf63b020893205a1865fa9f238bc81d63d1cd50bdb3d0a0958b007f4cdd84c2"
TRIGGER = "*[Z]& "
SECRET_BITS = 48
N_TRAIN, N_VALIDATION, N_TEST = 5000, 1000, 1000
STEPS = 12500
CHECKPOINT_EVERY = 1250
NATIVE_THRESHOLD = 41
ONE_PERCENT_THRESHOLD = 33
STUDENTS = ("sd14", "sana", "bksdm", "janus")
MODES = (("full", None), ("lora", 32), ("lora", 16), ("lora", 4))
CONDITIONS = ("plain", "triggered")

MODEL_REVISIONS = {
    "teacher_sd21": ("Manojb/stable-diffusion-2-1-base", "0094d483a120f3f33dafbd187ea4aa60d10de75c"),
    "sd14": ("CompVis/stable-diffusion-v1-4", "133a221b8aa7292a167afc5127cb63fb5005638b"),
    "sana": ("Efficient-Large-Model/Sana_600M_512px_diffusers", "83d7a190bfd1fd070570a793d2dab5c7a3231b9d"),
    "bksdm": ("nota-ai/bk-sdm-small", "572238db7ed3a10858900803f3fc8cca53e893e0"),
    "janus": ("deepseek-ai/Janus-Pro-1B", "960ab33191f61342a4c60ae74d8dc356a39fafcb"),
}
SOURCE_COMMITS = {
    "SleeperMark": "a78789cbac92ff5a63a2ad13885cf3893a3d9c4f",
    "baseline": "6773aa73fd36c93df4be921e112a960bbe75b289",
    "Malicious_quantization": "b43138075e6dbccf9fa6fc6ca95a0870aa203639",
    "Janus": "1daa72fa409002d40931bd7b36a9280362469ead",
}


def sha256(path: Path) -> str:
    if os.environ.get("SLEEPERMARK_SKIP_HASHES") == "1":
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def binomial_tail(bits: int, threshold: int) -> float:
    """P[X >= threshold] for X~Binomial(bits, 0.5), summed exactly in float."""
    if bits < 0 or not 0 <= threshold <= bits + 1:
        raise ValueError("invalid binomial parameters")
    return math.fsum(math.comb(bits, k) for k in range(threshold, bits + 1)) / (2**bits)


def job_grid() -> list[dict[str, Any]]:
    return [
        {"student": student, "mode": ("full" if mode == "full" else f"r{rank}"),
         "rank": rank, "steps": STEPS, "seed": 0}
        for student in STUDENTS
        for mode, rank in MODES
    ]


def rows_for_split(prompt_data: dict[str, Any], split: str) -> list[dict[str, Any]]:
    aliases = {"validation": ("validation", "val"), "test": ("test",), "train": ("train",)}
    for key in aliases[split]:
        value = prompt_data.get(key)
        if isinstance(value, list):
            return value
    raise ValueError(f"prompt data missing split {split}")


def validate_prompts(path: Path = PROMPTS) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"required baseline prompt list missing: {path}")
    digest = sha256(path)
    if digest != PROMPTS_SHA256:
        raise RuntimeError(f"baseline prompt SHA256 mismatch: expected {PROMPTS_SHA256}, found {digest}")
    data = read_json(path)
    counts = {}
    id_sets: dict[str, set[str]] = {}
    caption_sets: dict[str, set[str]] = {}
    for split, expected in (("train", N_TRAIN), ("validation", N_VALIDATION), ("test", N_TEST)):
        rows = rows_for_split(data, split)
        if len(rows) != expected:
            raise RuntimeError(f"{split} prompt count {len(rows)} != {expected}")
        ids, captions = [], []
        for index, row in enumerate(rows):
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise RuntimeError(f"{split}[{index}] has no prompt text")
            ids.append(str(row.get("image_id", row.get("id", index))))
            captions.append(" ".join(row["text"].casefold().split()))
            if TRIGGER in row["text"]:
                raise RuntimeError(f"owner trigger leaked into benchmark {split} prompt {index}")
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"duplicate image IDs within {split}")
        id_sets[split], caption_sets[split] = set(ids), set(captions)
        counts[split] = len(rows)
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if id_sets[left] & id_sets[right]:
            raise RuntimeError(f"benchmark image IDs overlap between {left} and {right}")
        if caption_sets[left] & caption_sets[right]:
            raise RuntimeError(f"benchmark captions overlap between {left} and {right}")
    return {"path": str(path), "sha256": digest, "counts": counts, "disjoint_ids": True, "disjoint_captions": True}


def make_secret(seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.getrandbits(1) for _ in range(SECRET_BITS)]


def summarize_bit_vectors(vectors: Iterable[Iterable[int]], secret: Iterable[int]) -> dict[str, Any]:
    key = [int(v) for v in secret]
    if len(key) != SECRET_BITS or any(v not in (0, 1) for v in key):
        raise ValueError("secret must contain exactly 48 binary values")
    matches = []
    for i, vector in enumerate(vectors):
        bits = [int(v) for v in vector]
        if len(bits) != SECRET_BITS or any(v not in (0, 1) for v in bits):
            raise ValueError(f"decoded vector {i} must contain exactly 48 binary values")
        matches.append(sum(a == b for a, b in zip(bits, key)))
    if not matches:
        raise ValueError("cannot score an empty sample")
    n = len(matches)
    return {
        "n": n,
        "bit_matches": matches,
        "mean_bit_accuracy": math.fsum(matches) / (n * SECRET_BITS),
        "native_tpr": sum(k >= NATIVE_THRESHOLD for k in matches) / n,
        "one_percent_nominal_tpr": sum(k >= ONE_PERCENT_THRESHOLD for k in matches) / n,
        "native_threshold_bits": NATIVE_THRESHOLD,
        "one_percent_threshold_bits": ONE_PERCENT_THRESHOLD,
        "nominal_native_fpr": binomial_tail(SECRET_BITS, NATIVE_THRESHOLD),
        "nominal_one_percent_fpr": binomial_tail(SECRET_BITS, ONE_PERCENT_THRESHOLD),
    }


def metric_from_score_file(path: Path, secret: list[int]) -> dict[str, Any]:
    payload = read_json(path)
    vectors = payload.get("decoded_bits")
    if vectors is None:
        raise ValueError(f"score file has no decoded_bits: {path}")
    result = summarize_bit_vectors(vectors, secret)
    result["score_file_sha256"] = sha256(path)
    return result


def initialize_results() -> None:
    """Create all expected result rows as pending, with no fabricated scores."""
    result_dir = WORK / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    long_path = result_dir / "summary_long.csv"
    cols = ["teacher", "student", "mode", "rank", "prompt_condition", "n_test", "BA", "native_tpr",
            "nominal_native_fpr", "tpr_at_nominal_1pct", "nominal_1pct_fpr", "empirical_fpr_native",
            "empirical_fpr_1pct", "n_null", "steps", "status"]
    records = [dict(teacher="SleeperMark-SD2.1", student="teacher", mode="teacher", rank="",
                    prompt_condition="triggered", n_test=N_TEST, BA="", native_tpr="",
                    nominal_native_fpr=binomial_tail(48, NATIVE_THRESHOLD), tpr_at_nominal_1pct="",
                    nominal_1pct_fpr=binomial_tail(48, ONE_PERCENT_THRESHOLD), empirical_fpr_native="",
                    empirical_fpr_1pct="", n_null="", steps=20000, status="pending")]
    for job in job_grid():
        for condition in CONDITIONS:
            records.append(dict(teacher="SleeperMark-SD2.1", student=job["student"], mode=job["mode"],
                                rank=job["rank"] or "", prompt_condition=condition, n_test=N_TEST, BA="",
                                native_tpr="", nominal_native_fpr=binomial_tail(48, NATIVE_THRESHOLD),
                                tpr_at_nominal_1pct="", nominal_1pct_fpr=binomial_tail(48, ONE_PERCENT_THRESHOLD),
                                empirical_fpr_native="", empirical_fpr_1pct="", n_null="", steps=STEPS,
                                status="pending"))
    _write_csv(long_path, cols, records)
    config_order = ["teacher"] + [f"{s}_{'full' if mode == 'full' else 'r' + str(rank)}"
                                    for s in STUDENTS for mode, rank in MODES]
    for condition, prefix in (("plain", "main"), ("triggered", "additional")):
        for metric, file_tag in (("BA", "native_ba"), ("native_tpr", "native_tpr"),
                                 ("tpr_at_nominal_1pct", "tpr_1pct")):
            path = result_dir / f"{prefix}_table_{file_tag}.csv"
            _write_csv(path, ["method", *config_order], [{"method": "SleeperMark", **{k: "N/A" for k in config_order}}])


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent, text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)

