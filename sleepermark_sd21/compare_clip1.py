"""Compare clip1 validation reports with the existing wm02 pilot at matched steps."""
from __future__ import annotations

import statistics
from pathlib import Path

import protocol as P

MATCH_FIELDS = ("weight", "prompt_sha256", "n", "seed", "steps", "cfg", "split")


def average(values):
    values = [x for x in values if x is not None]
    return statistics.mean(values) if values else None


def gradient_window(path, step, width=500):
    if not path.is_file():
        return None
    # A resumed run may have logged updates after its last saved checkpoint.
    # Keep the most recent occurrence of each step.
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = __import__("json").loads(line)
                n = int(row["step"])
                if max(0, step - width) < n <= step:
                    rows[n] = row
            except (ValueError, KeyError, TypeError):
                continue
    if not rows:
        return None
    return {"n": len(rows), "mean_before": average([r["before"] for r in rows.values()]),
            "mean_after": average([r["after"] for r in rows.values()]),
            "fraction_above_limit": average([r["before"] > r["max_grad_norm"] for r in rows.values()])}


def projection_summary(report):
    result = []
    rows = report.get("residual_projection", [])
    for t in sorted({r["timestep"] for r in rows}):
        for trigger in (False, True):
            group = [r for r in rows if r["timestep"] == t and r["triggered"] == trigger]
            if group:
                result.append({"timestep": t, "triggered": trigger,
                               "projection": average([r["projection"] for r in group]),
                               "cosine": average([r["cosine"] for r in group])})
    return result


def fmt(value):
    return "N/A" if value is None else f"{value:.5f}"


def write_comparison(root):
    old_root = P.WORK / "teacher" / "stage2_wm02"
    records, missing = [], []
    for folder in sorted((root / "validation").glob("step-*"), key=lambda p: int(p.name[5:])):
        if not (folder / "report.json").is_file():
            continue
        step = int(folder.name[5:])
        new = P.read_json(folder / "report.json")
        old_path = old_root / "validation" / folder.name / "report.json"
        old = P.read_json(old_path) if old_path.is_file() else None
        mismatch = old is not None and any(old["identity"].get(k) != new["identity"].get(k) for k in MATCH_FIELDS)
        if mismatch:
            missing.append(f"{folder.name}: validation protocol differs; comparison omitted")
            continue
        if old is None:
            missing.append(f"{folder.name}: old wm02 report unavailable")
        record = {"step": step, "gradient_clip1": gradient_window(root / "gradient_metrics.jsonl", step),
                  "projection_clip1": projection_summary(new), "conditions": {}}
        if old is not None:
            record["projection_wm02"] = projection_summary(old)
        for condition, new_metrics in new["conditions"].items():
            old_metrics = old["conditions"].get(condition) if old else None
            keys = ("ba", "detection_at_33", "detection_at_41")
            record["conditions"][condition] = {
                "clip1": {k: new_metrics[k] for k in keys},
                "wm02": {k: old_metrics[k] for k in keys} if old_metrics else None,
                "delta": {k: new_metrics[k] - old_metrics[k] for k in keys} if old_metrics else None,
                "quality_clip1": new_metrics.get("quality_mean"),
                "quality_wm02": old_metrics.get("quality_mean") if old_metrics else None}
        records.append(record)
    P.atomic_json(root / "comparison_wm02.json", {"checkpoints": records, "notes": missing,
        "gradient_note": "Pre/post global norms were not recorded for the old wm02 pilot."})
    lines = ["# wm02 clip1 vs wm02", "", "Matched validation protocol and checkpoints.", "",
             "| Step | Condition | BA old | BA clip1 | Δ BA | ≥33 old | ≥33 clip1 | ≥41 old | ≥41 clip1 |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for record in records:
        for condition, item in record["conditions"].items():
            old, new, delta = item["wm02"] or {}, item["clip1"], item["delta"] or {}
            lines.append(f"| {record['step']} | {condition} | {fmt(old.get('ba'))} | {fmt(new['ba'])} | "
                         f"{fmt(delta.get('ba'))} | {fmt(old.get('detection_at_33'))} | {fmt(new['detection_at_33'])} | "
                         f"{fmt(old.get('detection_at_41'))} | {fmt(new['detection_at_41'])} |")
    lines += ["", "## Gradient norms (clip1, preceding 500 updates)", "",
              "| Step | N | Before | After | Fraction above limit |", "|---:|---:|---:|---:|---:|"]
    for record in records:
        g = record["gradient_clip1"] or {}
        lines.append(f"| {record['step']} | {g.get('n', 0)} | {fmt(g.get('mean_before'))} | "
                     f"{fmt(g.get('mean_after'))} | {fmt(g.get('fraction_above_limit'))} |")
    lines += ["", "The old pilot did not record these global pre/post norms.", "",
              "## Triggered residual projection", "",
              "| Step | Timestep | Projection old | Projection clip1 | Cosine old | Cosine clip1 |",
              "|---:|---:|---:|---:|---:|---:|"]
    for record in records:
        old = {r["timestep"]: r for r in record.get("projection_wm02", []) if r["triggered"]}
        for row in record["projection_clip1"]:
            if not row["triggered"]:
                continue
            prev = old.get(row["timestep"], {})
            lines.append(f"| {record['step']} | {row['timestep']} | {fmt(prev.get('projection'))} | "
                         f"{fmt(row['projection'])} | {fmt(prev.get('cosine'))} | {fmt(row['cosine'])} |")
    lines += ["", "## Image quality", "",
              "| Step | Condition | Metric | Old | Clip1 |", "|---:|---|---|---:|---:|"]
    for record in records:
        for condition, item in record["conditions"].items():
            old, new = item["quality_wm02"] or {}, item["quality_clip1"] or {}
            for key in ("clip_score", "dreamsim_distance", "psnr_db"):
                lines.append(f"| {record['step']} | {condition} | {key} | {fmt(old.get(key))} | {fmt(new.get(key))} |")
    lines += ["", "Full plain/triggered projections and quality values are in comparison_wm02.json."]
    lines += ["- " + note for note in missing]
    (root / "comparison_wm02.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Comparison: {root / 'comparison_wm02.md'}", flush=True)
