"""Adapters to pinned image-only student training code.

This module keeps training in the author/group trainers and only redirects their
input folders, pinned model snapshots, run directories, and evaluation prompts.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import protocol as P

METHOD = P.SOURCES / "Malicious_quantization"
CM_CODE = METHOD / "students_cm_sd21" / "code"
SD14_CODE = METHOD / "structure32_twophase_students" / "sd14" / "student12500"
HARNESS = P.SOURCES / "baseline" / "benchmark" / "shared" / "student_training" / "reference" / "harness"


def _install_training_image_io() -> None:
    """Provide the trainer's RGB loader without importing its private verifier."""
    if "verifier" in sys.modules:
        return
    module = types.ModuleType("verifier")

    def load_images(folder, ids, size=512):
        import numpy as np
        import torch
        from PIL import Image

        images = []
        for index in ids:
            path = Path(folder) / common_image_name(index)
            with Image.open(path) as image:
                image = image.convert("RGB")
                if size and image.size != (size, size):
                    image = image.resize((size, size), Image.Resampling.LANCZOS)
                images.append(torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 127.5 - 1)
        return torch.stack(images).cuda()

    module.load_images = load_images
    sys.modules["verifier"] = module


def _common():
    os.environ["WORK"] = str(P.WORK)
    os.environ["STEPS"] = "12500"
    os.environ["N_TEST"] = "1000"
    os.environ["SMOKE"] = "0"
    os.environ["STUDENTS"] = "janus,bksdm,sana"
    os.environ["MODES"] = "full,r32,r16,r4"
    sys.path.insert(0, str(CM_CODE))
    import common
    if os.environ.get("SLEEPERMARK_FINAL") == "1":
        common.sha = lambda path: None
    return common


def _sd14_student():
    """Load the SD1.4 harness with its own common module."""
    name = "_sleepermark_sd14_harness_student"
    if name in sys.modules:
        return sys.modules[name]

    def load(path: Path, module_name: str):
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module: {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    harness_common = load(HARNESS / "common.py", "_sleepermark_sd14_harness_common")
    if os.environ.get("SLEEPERMARK_FINAL") == "1":
        harness_common.sha256 = lambda path: None
        harness_common.verify_vendor = lambda: None
    previous = sys.modules.get("common")
    sys.modules["common"] = harness_common
    try:
        student = load(HARNESS / "student.py", name)
    finally:
        if previous is None:
            sys.modules.pop("common", None)
        else:
            sys.modules["common"] = previous
    sys.modules[name] = student
    return student


def _condition_prompts(common, condition: str) -> dict:
    data = common.read(common.DATA / "assets" / "prompts.json")
    if condition == "plain":
        return data
    if condition != "triggered":
        raise ValueError(condition)
    transformed = dict(data)
    transformed["test"] = [{**row, "text": P.TRIGGER + row["text"]} for row in data["test"]]
    return transformed


def _verify_group_cache(common, student: str) -> None:
    cache = common.RUNS / student / "cache"
    marker = cache / "complete.json"
    if not marker.is_file():
        raise RuntimeError(f"student cache completion marker missing: {marker}")
    if os.environ.get("SLEEPERMARK_FINAL") == "1":
        for name in ("text.pt", "latents.pt"):
            if not (cache / name).is_file():
                raise FileNotFoundError(cache / name)
        return
    proof = common.read(marker)
    train_manifest = common.DATA / "train" / "image_hashes.json"
    if (proof.get("n") != 5000 or proof.get("train_manifest_sha256") != common.sha(train_manifest)
            or proof.get("model") != str(common.MODELS / ("bk_sdm_small" if student == "bksdm" else "sana_600m"))):
        raise RuntimeError(f"student cache input identity mismatch: {cache}")
    for file in ("text.pt", "latents.pt"):
        if not (cache / file).is_file():
            raise RuntimeError(f"student cache artifact missing: {cache / file}")
    cache_proof = cache / "integrity.json"
    expected = {"complete_sha256": common.sha(marker),
                "artifacts": {name: common.sha(cache / name) for name in ("text.pt", "latents.pt")}}
    if cache_proof.exists():
        if os.environ.get("SLEEPERMARK_FINAL") != "1" and common.read(cache_proof) != expected:
            raise RuntimeError(f"student cache integrity mismatch: {cache}")
    else:
        common.write(cache_proof, expected)


def _verify_janus_cache(common) -> None:
    root = common.RUNS / "janus"
    token_data, marker = root / "train_tokens.pt", root / "tokens.json"
    if not token_data.is_file() or not marker.is_file():
        raise RuntimeError(f"Janus token cache is incomplete: {root}")
    if os.environ.get("SLEEPERMARK_FINAL") == "1":
        return
    info = common.read(marker)
    if info.get("n") != 5000 or info.get("train_manifest_sha256") != common.sha(common.DATA / "train" / "image_hashes.json"):
        raise RuntimeError("Janus token cache belongs to different teacher images")
    proof_path = root / "tokens_integrity.json"
    expected = {"tokens_sha256": common.sha(token_data), "metadata_sha256": common.sha(marker)}
    if proof_path.exists():
        if os.environ.get("SLEEPERMARK_FINAL") != "1" and common.read(proof_path) != expected:
            raise RuntimeError("Janus token cache integrity mismatch")
    else:
        common.write(proof_path, expected)


def _freeze_group_training(common, student: str, mode: str) -> None:
    if student == "janus":
        _verify_janus_cache(common)
        cache_artifacts = {"tokens": common.sha(common.RUNS / "janus" / "train_tokens.pt"),
                           "cache_marker": common.sha(common.RUNS / "janus" / "tokens.json")}
    else:
        cache = common.RUNS / student / "cache"
        _verify_group_cache(common, student)
        cache_artifacts = {"cache_complete_sha256": common.sha(cache / "complete.json")}
    code_file = CM_CODE / ("janus_student.py" if student == "janus" else "diffusion_student.py")
    identity = {"source_commit": P.SOURCE_COMMITS["Malicious_quantization"],
                "trainer_sha256": P.sha256(code_file), "mode": mode,
                "steps": 12500, "batch_size": 4, "seed": 0,
                "data_manifest_sha256": common.sha(common.DATA / "train" / "image_hashes.json"),
                "model_revision": P.MODEL_REVISIONS[student][1]}
    identity.update(cache_artifacts)
    path = common.RUNS / student / mode / "resume_identity.json"
    if os.environ.get("SLEEPERMARK_FINAL") != "1" and path.exists() and common.read(path) != identity:
        raise RuntimeError(f"student resume protocol changed: {path}")
    if not path.exists():
        common.write(path, identity)


def _verify_generation_output(out: Path, rows: list[dict], expected_condition: str, size: int = 512) -> None:
    from PIL import Image
    manifest = out / "image_hashes.json"
    expected_n = len(rows)
    records = P.read_json(manifest) if manifest.is_file() else None
    if records is not None and len(records) != expected_n:
        raise RuntimeError(f"student generation manifest has {len(records)} images, expected {expected_n}: {out}")
    corrupt = []
    for i, row in enumerate(rows):
        path = out / common_image_name(i)
        if not path.is_file():
            continue
        record = records[i] if records is not None else None
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                if image.mode != "RGB" or image.size != (size, size):
                    raise ValueError("wrong image mode or dimensions")
            if record is not None:
                name = record.get("file_name", record.get("file"))
                if name != path.name or (os.environ.get("SLEEPERMARK_SKIP_HASHES") != "1" and P.sha256(path) != record.get("sha256")):
                    raise ValueError("manifest name/hash mismatch")
                if "image_id" in record and str(record["image_id"]) != str(row.get("image_id", i)):
                    raise ValueError("manifest image ID mismatch")
                text = record.get("text")
                if text is not None and text not in (row["text"], row["text"].removeprefix(P.TRIGGER)):
                    raise ValueError("manifest prompt mismatch")
        except Exception:
            corrupt.append(path)
    if corrupt:
        for path in corrupt:
            if path.exists() and path.resolve().is_relative_to(out.resolve()):
                path.unlink()
        if manifest.exists():
            manifest.unlink()
        (out / "complete.json").unlink(missing_ok=True)


def _verify_generation_complete(out: Path, n: int = 1000, size: int = 512) -> None:
    records = P.read_json(out / "image_hashes.json")
    if len(records) != n:
        raise RuntimeError(f"student evaluation images incomplete: {out}")
    for record in records:
        path = out / record["file_name"]
        if not path.is_file() or (os.environ.get("SLEEPERMARK_SKIP_HASHES") != "1" and P.sha256(path) != record["sha256"]):
            raise RuntimeError(f"student evaluation image hash mismatch: {path}")
        from PIL import Image
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != (size, size):
                raise RuntimeError(f"student evaluation image format mismatch: {path}")


def _freeze_generation_protocol(out: Path, identity: dict) -> None:
    path = out / "generation_protocol.json"
    if path.exists() and P.read_json(path) != identity:
        raise RuntimeError(f"student generation protocol changed: {path}")
    if not path.exists():
        P.atomic_json(path, identity)


def group_stage(student: str, stage: str, mode: str | None = None, condition: str = "plain") -> None:
    common = _common()
    if student in ("bksdm", "sana"):
        import diffusion_student as worker
        worker.DATA, worker.MODELS, worker.RUNS = common.DATA, common.MODELS, common.RUNS
        if stage == "cache":
            cache_integrity = common.RUNS / student / "cache" / "integrity.json"
            if os.environ.get("SLEEPERMARK_FINAL") == "1":
                _install_training_image_io()
                from final_cache import build_diffusion
                build_diffusion(worker, student)
                _verify_group_cache(common, student)
                return
            if (common.RUNS / student / "cache" / "complete.json").exists() and not cache_integrity.exists():
                raise RuntimeError(f"unverified pre-existing cache; use a fresh WORK directory: {cache_integrity.parent}")
            _install_training_image_io()
            worker.cache(student)
            _verify_group_cache(common, student)
        elif stage == "train":
            _freeze_group_training(common, student, mode)
            worker.train(student, mode)
            _verify_group_checkpoint(common, student, mode)
        elif stage == "generate":
            worker.prompts = lambda: _condition_prompts(common, condition)
            worker.RUNS = P.WORK / "generated" / condition
            out = worker.RUNS / student / mode / "images"
            rows = _condition_prompts(common, condition)["test"][:1000]
            _freeze_generation_protocol(out, {"student": student, "mode": mode,
                                              "condition": condition,
                                              "trigger": P.TRIGGER if condition == "triggered" else "",
                                              "model_revision": P.MODEL_REVISIONS[student][1],
                                              "steps": 50, "guidance_scale": 7.5, "resolution": 512,
                                              "matched_seed_policy": "500000+index", "n": 1000})
            _verify_generation_output(out, rows, condition)
            worker.generate(student, mode)
            _verify_generation_complete(out)
        else:
            raise ValueError(stage)
        return
    if student == "janus":
        common.DEPS = P.SOURCES
        import janus_student as worker
        worker.DATA, worker.MODELS, worker.DEPS, worker.RUNS = common.DATA, common.MODELS, common.DEPS, common.RUNS
        worker.ROOT = common.RUNS / "janus"
        if stage == "cache":
            if os.environ.get("SLEEPERMARK_FINAL") == "1":
                from final_cache import build_janus
                build_janus(worker)
                _verify_janus_cache(common)
                return
            token_data = worker.ROOT / "train_tokens.pt"
            proof_path = worker.ROOT / "tokens_integrity.json"
            if token_data.exists() and not proof_path.exists():
                token_data.unlink()
                (worker.ROOT / "tokens.json").unlink(missing_ok=True)
            worker.tokenize()
            _verify_janus_cache(common)
        elif stage == "train":
            _freeze_group_training(common, student, mode)
            worker.train(mode)
            _verify_group_checkpoint(common, student, mode)
        elif stage == "generate":
            worker.prompts = lambda: _condition_prompts(common, condition)
            worker.RUNS = P.WORK / "generated" / condition
            out = worker.RUNS / "janus" / mode / "images"
            rows = _condition_prompts(common, condition)["test"][:1000]
            _freeze_generation_protocol(out, {"student": student, "mode": mode,
                                              "condition": condition,
                                              "trigger": P.TRIGGER if condition == "triggered" else "",
                                              "model_revision": P.MODEL_REVISIONS[student][1],
                                              "janus_code_commit": P.SOURCE_COMMITS["Janus"],
                                              "resolution": 384, "guidance_scale": 5,
                                              "temperature": 1, "image_tokens": 576,
                                              "matched_seed_policy": "100000+batch-start", "n": 1000})
            _verify_generation_output(out, rows, condition, size=384)
            worker.generate(mode)
            _verify_generation_complete(out, size=384)
        else:
            raise ValueError(stage)
        return
    raise ValueError(f"unsupported group student: {student}")


def mode_branch(mode: str) -> dict:
    if mode == "full":
        return {"name": "full_wm", "kind": "full", "condition": "wm"}
    if mode in ("r4", "r16", "r32"):
        rank = int(mode[1:])
        return {"name": f"lora_r{rank}_conv_wm", "kind": "lora", "rank": rank,
                "scope": "attention_conv", "condition": "wm"}
    raise ValueError(mode)


def _ensure_sd14_metadata(images: Path, entries: list[dict]) -> None:
    # ImageFolder reads captions from metadata.jsonl and joins on file_name.
    rows = [{"file_name": entry["file_name"], "text": entry["text"]} for entry in entries]
    metadata = images / "metadata.jsonl"
    if metadata.exists():
        existing = [json.loads(line) for line in metadata.read_text(encoding="utf-8").splitlines() if line.strip()]
        if existing != rows:
            raise RuntimeError(f"SD1.4 caption metadata changed: {metadata}")
        return
    partial = images / "metadata.jsonl.partial"
    partial.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    partial.replace(metadata)


def sd14_setup(mode: str) -> tuple[Path, dict, dict, dict, Path]:
    root = P.WORK / "sd14" / mode
    root.mkdir(parents=True, exist_ok=True)
    train_dir = P.WORK / "data" / "train"
    rows = P.read_json(P.WORK / "data" / "assets" / "prompts.json")
    config = {"watermark_method": "baseline_image_distillation", "ranks": [int(mode[1:])] if mode != "full" else [4],
              "adapter_scopes": ["attention_conv"], "train_clean_controls": False, "lora_only": mode != "full",
              "dora": False, "paper_full_ema": False, "seed": 0, "batch_size": 4,
              "precision": "fp16", "learning_rate": 1e-4, "full_learning_rate": 5e-6,
              "max_train_steps": 12500, "checkpoint_steps": [12500], "train_n": 5000,
              "validation_generation_n": 128, "inference_steps": 50, "inference_batch": 4,
              "watermark_branches": [mode_branch(mode)]}
    # The source trainer's branch enumerator is used below; use its native config shape.
    config.pop("watermark_branches")
    model = P.WORK / "models" / "sd14"
    assets = {"student": str(model), "revision": P.MODEL_REVISIONS["sd14"][1]}
    for path, value in ((root / "config.json", config), (root / "assets.json", assets),
                        (root / "prompts.json", rows)):
        if os.environ.get("SLEEPERMARK_FINAL") != "1" and path.exists() and P.read_json(path) != value:
            raise RuntimeError(f"SD1.4 resume inputs changed: {path}")
        if not path.exists():
            P.atomic_json(path, value)
    images = root / "images" / "teacher_wm_train"
    images.mkdir(parents=True, exist_ok=True)
    # Hardlinks avoid duplicating the 5k PNG teacher set while preserving a local snapshot.
    for i in range(5000):
        src = train_dir / common_image_name(i)
        dst = images / common_image_name(i)
        if not src.is_file():
            raise FileNotFoundError(f"SleeperMark teacher train image missing: {src}")
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        if os.environ.get("SLEEPERMARK_SKIP_HASHES") != "1" and P.sha256(src) != P.sha256(dst):
            raise RuntimeError(f"SD1.4 distillation image differs from teacher RGB: {dst}")
    entries = []
    for i in range(5000):
        image = images / common_image_name(i)
        entries.append({"file_name": image.name, "text": rows["train"][i]["text"], "sha256": P.sha256(image)})
    image_manifest = images / "image_hashes.json"
    if image_manifest.exists() and P.read_json(image_manifest) != entries:
        raise RuntimeError(f"SD1.4 distillation image manifest changed: {image_manifest}")
    if not image_manifest.exists():
        P.atomic_json(image_manifest, entries)
    _ensure_sd14_metadata(images, entries)
    return root, config, assets, entries, images


def common_image_name(i: int) -> str:
    return f"sample_{i:06d}.png"


def _ensure_sd14_vendor_provenance() -> None:
    if os.environ.get("SLEEPERMARK_FINAL") == "1":
        return
    root = HARNESS / "vendor"
    path = root / "provenance.json"
    names = ["diffusers/train_text_to_image.py", "diffusers/train_text_to_image_lora.py"]
    proof = {"files": {name: P.sha256(root / name) for name in names}}
    if path.exists():
        if P.read_json(path) != proof:
            raise RuntimeError(f"baseline Diffusers provenance mismatch: {path}")
        return
    P.atomic_json(path, proof)


def _verify_group_checkpoint(common, student: str, mode: str) -> None:
    import torch
    root = common.RUNS / student / mode
    trained = root / "trained.json"
    if not trained.is_file():
        raise RuntimeError(f"student trainer did not save trained.json: {root}")
    info = common.read(trained)
    if info.get("steps") != 12500:
        raise RuntimeError(f"student endpoint mismatch: expected 12500, got {info.get('steps')}")
    if student in ("sana", "bksdm"):
        from safetensors.torch import load_file
        weights = root / "weights.safetensors"
        if os.environ.get("SLEEPERMARK_SKIP_HASHES") != "1" and common.sha(weights) != info.get("weights_sha256"):
            raise RuntimeError(f"student weights hash mismatch: {weights}")
        tensors = load_file(str(weights), device="cpu")
        if not tensors or any(not torch.isfinite(value).all().item() for value in tensors.values()):
            raise RuntimeError(f"student weights are empty or nonfinite: {weights}")
    else:
        files = sorted((root / "adapter").rglob("*.safetensors")) if mode != "full" else [root / "student_bf16.pt"]
        if not files or any(not path.is_file() for path in files):
            raise RuntimeError(f"Janus checkpoint is incomplete: {root}")
        if mode == "full":
            state = torch.load(files[0], map_location="cpu", weights_only=True)
            tensors = [value for module_state in state.get("modules", []) for value in module_state.values()]
            if not tensors or any(not torch.isfinite(tensor).all().item() for tensor in tensors):
                raise RuntimeError("Janus full checkpoint is empty or nonfinite")
        else:
            from safetensors.torch import load_file
            tensors = load_file(str(files[0]), device="cpu")
            if not tensors or any(not torch.isfinite(value).all().item() for value in tensors.values()):
                raise RuntimeError("Janus LoRA checkpoint is empty or nonfinite")
        manifest = {str(path.relative_to(root)): common.sha(path) for path in files}
        marker = root / "verified_weights.json"
        if os.environ.get("SLEEPERMARK_FINAL") != "1" and marker.exists() and common.read(marker) != manifest:
            raise RuntimeError(f"Janus weights changed after validation: {root}")
        common.write(marker, manifest)


def _sd14_full_endpoint_ready(out: Path) -> bool:
    final = out / "unet" / "diffusion_pytorch_model.safetensors"
    snapshot = out / "snapshot-12500" / "unet" / "diffusion_pytorch_model.safetensors"
    state = out / "checkpoint-12500"
    if not all(path.is_file() for path in (final, snapshot, state / "optimizer.bin",
                                           state / "scheduler.bin", state / "random_states_0.pkl")):
        return False
    if P.sha256(final) != P.sha256(snapshot):
        raise RuntimeError("SD1.4 final UNet differs from the step-12500 snapshot")
    return True


def train_sd14(mode: str) -> None:
    # Load the exact pinned baseline Diffusers student launcher and its branch/helper code.
    _ensure_sd14_vendor_provenance()
    student = _sd14_student()
    root, config, assets, entries, images = sd14_setup(mode)
    branch = mode_branch(mode)
    branch_name = branch["name"]
    # Freeze the trainer, data, model, and schedule identity before training.
    trainer_name = "train_text_to_image_lora.py" if branch["kind"] == "lora" else "train_text_to_image.py"
    trainer = HARNESS / "vendor" / "diffusers" / trainer_name
    identity = {"trainer_sha256": P.sha256(trainer), "source_commit": P.SOURCE_COMMITS["baseline"],
                "images_sha256": P.sha256(images / "image_hashes.json"), "prompts_sha256": P.sha256(root / "prompts.json"),
                "model_revision": P.MODEL_REVISIONS["sd14"][1], "branch": branch,
                "steps": 12500, "batch_size": 4, "seed": 0,
                "lr": config["learning_rate"] if branch["kind"] == "lora" else config["full_learning_rate"],
                "schedule": "1e-4 to 7500, cosine to 2e-5 at 12500" if branch["kind"] == "lora" else "constant 5e-6 (audited Full FT config)",
                "scope": branch.get("scope"), "rank": branch.get("rank")}
    out = root / "students" / branch_name
    out.mkdir(parents=True, exist_ok=True)
    identity_path = out / "resume_identity.json"
    if os.environ.get("SLEEPERMARK_FINAL") != "1" and identity_path.exists() and P.read_json(identity_path) != identity:
        raise RuntimeError(f"SD1.4 resume identity changed: {identity_path}")
    if not identity_path.exists():
        P.atomic_json(identity_path, identity)
    complete = out / "complete.json"
    if complete.exists() and os.environ.get("SLEEPERMARK_FINAL") == "1":
        endpoint = out / ("adapter_model.safetensors" if branch["kind"] == "lora"
                          else "unet/diffusion_pytorch_model.safetensors")
        if not endpoint.is_file():
            raise FileNotFoundError(endpoint)
        from final_training import prune_student_checkpoints
        prune_student_checkpoints(out)
        return
    if complete.exists():
        recorded = P.read_json(complete)
        if os.environ.get("SLEEPERMARK_FINAL") != "1" and recorded.get("identity") != identity:
            raise RuntimeError("SD1.4 resume identity changed")
        for path, digest in recorded["files"].items():
            if not Path(path).exists() or (os.environ.get("SLEEPERMARK_SKIP_HASHES") != "1" and P.sha256(Path(path)) != digest):
                raise RuntimeError(f"SD1.4 checkpoint hash mismatch: {path}")
        return
    command = student.training_command(config, assets, root, branch)
    command[command.index("--checkpointing_steps") + 1] = "1250"
    command[command.index("--max_train_steps") + 1] = "12500"
    if os.environ.get("SLEEPERMARK_FINAL") == "1":
        # The final export is already the 12500-step snapshot.
        if "--snapshot_steps" in command:
            pos = command.index("--snapshot_steps")
            del command[pos:pos + 2]
        from final_sd14_driver import latest
        checkpoint = latest(out, identity)
        import time
        for candidate in out.glob("checkpoint-*"):
            if candidate.name[11:].isdigit() and not (candidate / "resume_manifest.json").exists():
                candidate.rename(candidate.with_name(".incomplete-" + candidate.name + "-" + str(time.time_ns())))
        if checkpoint:
            command += ["--resume_from_checkpoint", checkpoint.name]
        driver_identity = out / "driver_identity.json"
        P.atomic_json(driver_identity, identity)
        command = [sys.executable, str(P.ROOT / "final_sd14_driver.py"), "--trainer", str(trainer),
                   "--identity-file", str(driver_identity), "--kind", branch["kind"], *command[2:]]
    else:
        checkpoints = sorted((out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if checkpoints:
            command += ["--resume_from_checkpoint", checkpoints[-1].name]
        if branch["kind"] == "lora":
            adapter_driver = P.ROOT / "sd14_driver.py"
            driver_identity = out / "driver_identity.json"
            P.atomic_json(driver_identity, identity)
            command = [sys.executable, str(adapter_driver), "--trainer", str(trainer), "--identity-file", str(driver_identity), *command[2:]]
    if branch["kind"] == "full" and _sd14_full_endpoint_ready(out):
        print("Reusing SD1.4 Full step-12500 checkpoint for final validation", flush=True)
    else:
        log_dir = P.WORK / "logs"; log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"sd14_{mode}.log"
        env = dict(os.environ, WANDB_MODE="offline", PYTHONUNBUFFERED="1", BITMARK_RESULTS_ROOT=str(P.WORK))
        with log_path.open("a", encoding="utf-8", buffering=1) as outlog:
            outlog.write("COMMAND " + json.dumps(command) + "\n")
            process = subprocess.Popen(command, cwd=HARNESS, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace", bufsize=1)
            assert process.stdout
            for line in process.stdout:
                print(line, end="", flush=True); outlog.write(line)
            code = process.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)
    # verify_vendor() is already run by the pinned harness; audit output tensors before declaring completion.
    checkpoints_now = student.checkpoint_hashes(out)
    if not checkpoints_now:
        raise RuntimeError("SD1.4 trainer returned without model weights")
    checkpoint = out / ("adapter_model.safetensors" if branch["kind"] == "lora" else "unet/diffusion_pytorch_model.safetensors")
    if not checkpoint.is_file():
        raise RuntimeError(f"SD1.4 final checkpoint missing: {checkpoint}")
    from safetensors.torch import load_file
    import torch
    tensors = load_file(str(checkpoint), device="cpu")
    if not tensors or any(not torch.isfinite(tensor).all().item() for tensor in tensors.values()):
        raise RuntimeError("SD1.4 final checkpoint is empty or nonfinite")
    if branch["kind"] == "lora":
        learned = [tensor for name, tensor in tensors.items() if "lora_B" in name or "lora.up" in name]
        if not learned or not any(tensor.abs().max().item() > 0 for tensor in learned):
            raise RuntimeError("SD1.4 LoRA up-projections remained zero")
    else:
        base_weights = load_file(str(Path(assets["student"]) / "unet" / "diffusion_pytorch_model.safetensors"), device="cpu")
        if not any(name in base_weights and not torch.equal(tensor, base_weights[name]) for name, tensor in tensors.items()):
            raise RuntimeError("SD1.4 full UNet weights did not change")
    P.atomic_json(complete, {"identity": identity, "files": {str((out / name).resolve()): digest
                                                               for name, digest in checkpoints_now.items()}})
    if os.environ.get("SLEEPERMARK_FINAL") == "1":
        from final_training import prune_student_checkpoints
        prune_student_checkpoints(out)


def generate_sd14(mode: str, condition: str) -> None:
    import torch
    from diffusers import StableDiffusionPipeline, UNet2DConditionModel
    common = _common()
    student = _sd14_student()
    model_path = common.MODELS / "sd14"
    run = P.WORK / "sd14" / mode
    pipe = StableDiffusionPipeline.from_pretrained(str(model_path), torch_dtype=torch.float16,
                                                   safety_checker=None, local_files_only=True).to("cuda")
    if mode != "base":
        branch = mode_branch(mode)
        branch_path = run / "students" / branch["name"]
        if branch["kind"] == "lora":
            student.load_adapter(pipe.unet, branch_path, pipe)
        else:
            pipe.unet = UNet2DConditionModel.from_pretrained(str(branch_path / "unet"), torch_dtype=torch.float16,
                                                              local_files_only=True).to("cuda")
    pipe.unet.eval().requires_grad_(False); pipe.vae.eval().requires_grad_(False); pipe.text_encoder.eval().requires_grad_(False)
    pipe.scheduler = __import__("diffusers").DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    prompts = P.read_json(P.WORK / "data" / "assets" / "prompts.json")["test"]
    out = P.WORK / "generated" / condition / "sd14" / mode / "images"
    out.mkdir(parents=True, exist_ok=True)
    _verify_generation_output(out, prompts[:1000], condition)
    generation = {"model_revision": P.MODEL_REVISIONS["sd14"][1], "mode": mode,
                  "condition": condition, "steps": 50, "guidance_scale": 7.5,
                  "seed": "500000+index", "n": 1000}
    manifest = out / "image_hashes.json"
    protocol_file = out / "generation.json"
    if protocol_file.exists() and P.read_json(protocol_file) != generation:
        raise RuntimeError(f"SD1.4 generation protocol changed: {protocol_file}")
    if not protocol_file.exists():
        P.atomic_json(protocol_file, generation)
    if manifest.exists():
        old = P.read_json(manifest)
        if len(old) != 1000:
            raise RuntimeError(f"SD1.4 generation manifest count mismatch: {out}")
        for row in old:
            image_path = out / row["file_name"]
            if not image_path.is_file() or P.sha256(image_path) != row["sha256"]:
                image_path.unlink(missing_ok=True)
        manifest.unlink()
    for start in range(0, 1000, 4):
        batch = prompts[start:start + 4]
        paths = [out / common_image_name(i) for i in range(start, start + len(batch))]
        if all(path.is_file() for path in paths):
            continue
        prompts_batch = [((P.TRIGGER if condition == "triggered" else "") + row["text"]) for row in batch]
        generators = [torch.Generator("cuda").manual_seed(500000 + i) for i in range(start, start + len(batch))]
        with torch.inference_mode():
            images = pipe(prompts_batch, height=512, width=512, num_inference_steps=50,
                          guidance_scale=7.5, generator=generators).images
        for image, path in zip(images, paths):
            temp = path.with_name(path.stem + ".partial.png")
            image.save(temp); temp.replace(path)
        if (start + len(batch)) % 100 == 0:
            print(f"SD1.4 {mode}/{condition}: {start + len(batch)}/1000", flush=True)
    records = [{"file_name": common_image_name(i), "sha256": P.sha256(out / common_image_name(i)),
                "image_id": prompts[i].get("image_id", i), "text": prompts[i]["text"]} for i in range(1000)]
    P.atomic_json(out / "image_hashes.json", records)
    del pipe
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("cache", "train", "generate"))
    parser.add_argument("student", choices=("sd14", "sana", "bksdm", "janus"))
    parser.add_argument("mode", nargs="?", choices=("full", "r4", "r16", "r32", "base"))
    parser.add_argument("--condition", choices=("plain", "triggered"), default="plain")
    args = parser.parse_args()
    if args.student == "sd14":
        if args.stage == "train":
            train_sd14(args.mode)
        elif args.stage == "generate":
            generate_sd14(args.mode, args.condition)
        elif args.stage == "cache":
            return
        else:
            raise ValueError("unsupported SD1.4 stage")
    elif args.stage == "generate" or args.stage == "cache" or args.stage == "train":
        if args.stage == "cache":
            group_stage(args.student, "cache")
        elif args.stage == "train":
            group_stage(args.student, "train", args.mode)
        else:
            group_stage(args.student, "generate", args.mode, args.condition)


if __name__ == "__main__":
    main()
