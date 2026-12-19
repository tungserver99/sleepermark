"""Read existing text and offline W&B logs without syncing or modifying them."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

METRICS = {
    "Validation/accWM_noDistort": "stage1",
    "Train/secret_loss": "stage1",
    "Gradient/lr": "stage1",
    "Train/lr": "stage2",
    "Validation/accuracy": "stage2",
    "Train/triggerLoss_wm": "stage2",
    "Train/triggerLoss_preserv": "stage2",
    "Train/noTrigger_preservLoss": "stage2",
}


def collect(roots: list[Path], output: Path) -> dict:
    found, errors, seen = {}, [], set()
    metric_file = output / "training_metrics.jsonl"

    def emit(handle, key, value, step, source, stage=None):
        key = key.strip()
        if key not in METRICS or isinstance(value, bool):
            return
        try:
            value = float(value)
        except (TypeError, ValueError):
            return
        if not __import__("math").isfinite(value):
            return
        stage = stage or METRICS[key]
        handle.write(json.dumps({"stage": stage, "metric": key, "value": value,
                                 "step": step, "source": str(source)}, ensure_ascii=False) + "\n")
        label = stage + ":" + key
        item = found.setdefault(label, {"count": 0, "min": value, "max": value})
        item.update(count=item["count"] + 1, min=min(item["min"], value),
                    max=max(item["max"], value), last=value, last_step=step, source=str(source))

    def mapping(handle, obj, path, stage):
        if not isinstance(obj, dict):
            return
        step = obj.get("_step", obj.get("global_step", obj.get("Validation/global_step",
               obj.get("Validation/step", obj.get("Train/global_step",
               obj.get("Train/step", obj.get("Gradient/step")))))))
        for key, value in obj.items():
            emit(handle, key, value, step, path, stage)

    with metric_file.open("w", encoding="utf-8") as out:
        for root in roots:
            if not root.exists():
                continue
            for directory, dirs, files in os.walk(root, followlinks=False):
                dirs[:] = [d for d in dirs if d not in {"__pycache__", ".git", "media"}]
                for filename in files:
                    path = Path(directory) / filename
                    if path.suffix.lower() not in {".wandb", ".log", ".json", ".jsonl"}:
                        continue
                    resolved = path.resolve()
                    if resolved in seen:
                        continue
                    seen.add(resolved)
                    lower = str(path).lower()
                    stage = "stage1" if "stage1" in lower else "stage2" if "stage2" in lower else None
                    try:
                        if path.suffix == ".wandb":
                            from wandb.sdk.internal.datastore import DataStore
                            from wandb.proto.wandb_internal_pb2 import Record
                            store = DataStore()
                            store.open_for_scan(str(path))
                            try:
                                while True:
                                    data = store.scan_data()
                                    if data is None:
                                        break
                                    record = Record()
                                    record.ParseFromString(data)
                                    if record.HasField("history"):
                                        obj = {}
                                        for item in record.history.item:
                                            key = item.key or "/".join(item.nested_key)
                                            try:
                                                obj[key] = json.loads(item.value_json)
                                            except (ValueError, TypeError):
                                                pass
                                        if "_step" not in obj and hasattr(record.history, "step") and record.history.HasField("step"):
                                            obj.setdefault("_step", record.history.step.num)
                                        mapping(out, obj, path, stage)
                            finally:
                                store.close()
                        elif path.suffix == ".json" and filename in {"wandb-summary.json", "wandb-summary.jsonl"}:
                            mapping(out, json.loads(path.read_text(encoding="utf-8")), path, stage)
                        elif path.suffix == ".jsonl":
                            if "history" not in filename.lower():
                                continue
                            with path.open(encoding="utf-8", errors="replace") as stream:
                                for line in stream:
                                    try:
                                        mapping(out, json.loads(line), path, stage)
                                    except ValueError:
                                        pass
                        elif path.suffix == ".log":
                            with path.open(encoding="utf-8", errors="replace") as stream:
                                for line in stream:
                                    step_match = re.search(r"(?:Global step |(?:global_step|step)[=: ]+)(\d+)", line, re.I)
                                    step = int(step_match.group(1)) if step_match else None
                                    loss = re.search(r"Secret loss\s*=\s*([-+\d.eE]+)", line)
                                    if loss and stage == "stage1":
                                        emit(out, "Train/secret_loss", loss.group(1), step, path, stage)
                                    for key in METRICS:
                                        match = re.search(re.escape(key) + r"\s*[:=]\s*([-+\d.eE]+)", line)
                                        if match:
                                            emit(out, key, match.group(1), step, path, stage)
                                    if stage == "stage2":
                                        for key in ("triggerLoss_wm", "triggerLoss_preserv", "noTrigger_preservLoss"):
                                            match = re.search(re.escape(key) + r"\s*[:=]\s*([-+\d.eE]+)", line)
                                            if match:
                                                emit(out, "Train/" + key, match.group(1), step, path, stage)
                    except Exception as exc:
                        errors.append({"source": str(path), "error": str(exc)})
    return {"metrics": found, "missing": [k for k in METRICS if not any(
        name.endswith(":" + k) for name in found)], "read_errors": errors,
        "details": str(metric_file)}
