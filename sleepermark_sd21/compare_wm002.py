"""Compare the 0.02 / clip 1.0 pilot against existing matched validation reports."""
from __future__ import annotations

from compare_clip1 import average, fmt, gradient_window, projection_summary
import protocol as P

PROTOCOL = ("prompt_sha256", "n", "seed", "steps", "cfg", "split")


def read_report(path, expected_weight):
    if not path.is_file():
        return None
    report = P.read_json(path)
    if report["identity"].get("weight") != expected_weight:
        raise ValueError(f"Unexpected watermark weight in {path}")
    return report


def matched(left, right):
    return all(left["identity"].get(k) == right["identity"].get(k) for k in PROTOCOL)


def write_comparison(root):
    teacher = P.WORK / "teacher"
    ref_root = teacher / "stage2_wm02_clip1"
    records, notes = [], []
    for folder in sorted((root / "validation").glob("step-*"), key=lambda p: int(p.name[5:])):
        step = int(folder.name[5:])
        new = read_report(folder / "report.json", 0.02)
        if new is None:
            continue
        refs = {"wm02_clip1": read_report(ref_root / "validation" / folder.name / "report.json", 0.2)}
        if step == 2000:
            refs["original_002_clip1e-5"] = read_report(
                teacher / "pilot_validation_reference" / "baseline_wm002_step2000" / "report.json", 0.02)
        for label, ref in list(refs.items()):
            if ref is None or not matched(new, ref):
                notes.append(f"{folder.name}: {label} unavailable or validation protocol differs")
                del refs[label]
        reports = {"wm002_clip1": new, **refs}
        item = {"step": step, "models": {}, "gradient_new": gradient_window(root / "gradient_metrics.jsonl", step),
                "gradient_wm02_clip1": gradient_window(ref_root / "gradient_metrics.jsonl", step)}
        for label, report in reports.items():
            item["models"][label] = {
                "conditions": {condition: {"ba": m["ba"], "detection_at_33": m["detection_at_33"],
                    "detection_at_41": m["detection_at_41"], "quality": m.get("quality_mean", {})}
                    for condition, m in report["conditions"].items()},
                "projection": projection_summary(report), "quality_errors": report.get("quality_errors", {})}
        records.append(item)
    P.atomic_json(root / "comparison_wm002.json", {"checkpoints": records, "notes": notes})
    lines = ["# Stage 2: weight 0.02, clip 1.0", "",
             "The wm02_clip1 reference uses weight 0.2 and clip 1.0. The optional original reference uses weight 0.02 and clip 1e-5.",
             "", "| Step | Model | Condition | BA | Detection ≥33 | Detection ≥41 | CLIPScore | DreamSim | PSNR dB |",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        for label, model in row["models"].items():
            for condition, m in model["conditions"].items():
                q = m["quality"]
                lines.append(f"| {row['step']} | {label} | {condition} | {fmt(m['ba'])} | "
                    f"{fmt(m['detection_at_33'])} | {fmt(m['detection_at_41'])} | {fmt(q.get('clip_score'))} | "
                    f"{fmt(q.get('dreamsim_distance'))} | {fmt(q.get('psnr_db'))} |")
    lines += ["", "## Gradient norms (preceding 500 steps)", "",
              "| Step | Model | N | Before | After | Fraction above limit |", "|---:|---|---:|---:|---:|---:|"]
    for row in records:
        for label, key in (("wm002_clip1", "gradient_new"), ("wm02_clip1", "gradient_wm02_clip1")):
            g = row[key] or {}
            lines.append(f"| {row['step']} | {label} | {g.get('n', 0)} | {fmt(g.get('mean_before'))} | "
                         f"{fmt(g.get('mean_after'))} | {fmt(g.get('fraction_above_limit'))} |")
    lines += ["", "## Residual projection", "",
              "| Step | Model | Timestep | Trigger | Projection | Cosine |", "|---:|---|---:|---|---:|---:|"]
    for row in records:
        for label, model in row["models"].items():
            for p in model["projection"]:
                lines.append(f"| {row['step']} | {label} | {p['timestep']} | {p['triggered']} | "
                             f"{fmt(p['projection'])} | {fmt(p['cosine'])} |")
    lines += ["", *["- " + note for note in notes]]
    (root / "comparison_wm002.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Comparison: {root / 'comparison_wm002.md'}", flush=True)
