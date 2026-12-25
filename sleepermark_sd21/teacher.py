"""SD2.1 SleeperMark teacher adaptation around the pinned official scripts."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import protocol as P
from data_prep import prepare_coco, prepare_stage2_prompts


def stage_done(name: str, identity: dict) -> bool:
    marker = P.WORK / "stages" / f"{name}.DONE.json"
    if not marker.is_file():
        return False
    old = P.read_json(marker)
    if old.get("identity") != identity:
        raise RuntimeError(f"completed stage identity changed: {name}")
    for path, digest in old.get("artifacts", {}).items():
        if not Path(path).is_file() or P.sha256(Path(path)) != digest:
            raise RuntimeError(f"completed stage artifact changed: {path}")
    return True


def mark_done(name: str, identity: dict, paths: list[Path]) -> None:
    artifacts = {str(p.resolve()): P.sha256(p) for p in paths if p.is_file()}
    if len(artifacts) != len(paths):
        raise RuntimeError(f"stage {name} artifact set incomplete")
    P.atomic_json(P.WORK / "stages" / f"{name}.DONE.json", {"identity": identity, "artifacts": artifacts})


def _adapter_header(stage: str) -> str:
    if stage not in {"Stage1", "Stage2"}:
        raise ValueError(f"unsupported SleeperMark stage: {stage}")
    return (
        "# SLEEPERMARK_SD21_ADAPTER_V1\n"
        "import sys as _sleepermark_sys\n"
        "from pathlib import Path as _sleepermark_path\n"
        f"_sleepermark_sys.path.insert(0, str(_sleepermark_path(__file__).resolve().parents[2] / 'vendor' / 'SleeperMark' / '{stage}'))\n"
    )


def _log_run(name: str, command: list[str], cwd: Path, env: dict[str, str]) -> None:
    log_dir = P.WORK / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{name}.log"
    with path.open("a", encoding="utf-8", buffering=1) as out:
        out.write("COMMAND " + json.dumps(command, ensure_ascii=False) + "\n")
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1)
        assert proc.stdout
        for line in proc.stdout:
            print(line, end="", flush=True)
            out.write(line)
        code = proc.wait()
        if code:
            P.atomic_json(P.WORK / "FAILED.json", {"status": "FAILED", "stage": name,
                                                      "return_code": code, "log": str(path)})
            raise subprocess.CalledProcessError(code, command)


def stage1_script() -> Path:
    source = P.SOURCES / "SleeperMark" / "Stage1" / "train.py"
    target = P.WORK / "adapters" / "stage1_train_sd21.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    text = source.read_text(encoding="utf-8")
    if "# SLEEPERMARK_SD21_ADAPTER_V1" in text:
        target.write_text(text, encoding="utf-8")
        return target
    replacements = [
        ("parser.add_argument(\"--adam_weight_decay\", type=float, default=0.01, help=\"Weight decay to use.\")",
         "parser.add_argument(\"--adam_weight_decay\", type=float, default=0.01, help=\"Weight decay to use.\")\n"
         "parser.add_argument(\"--gradient_accumulation_steps\", type=int, default=1)\n"
         "parser.add_argument(\"--resume_from_checkpoint\", type=str, default=None)"),
        ("    global_step = args.start_step\n    min_loss=10000",
         "    global_step = args.start_step\n    if args.resume_from_checkpoint:\n"
         "        accelerator.load_state(args.resume_from_checkpoint)\n"
         "        global_step = int(Path(args.resume_from_checkpoint).name.split('-')[-1])\n"
         "    micro_step = 0\n    min_loss=10000"),
        ("        optimizer.zero_grad()\n        accelerator.backward(loss)\n"
         "        accelerator.clip_grad_norm_(params_to_optimize, args.max_grad_norm)\n"
         "        optimizer.step()\n        lr_scheduler.step()",
         "        if micro_step % args.gradient_accumulation_steps == 0:\n            optimizer.zero_grad(set_to_none=True)\n"
         "        accelerator.backward(loss / args.gradient_accumulation_steps)\n"
         "        micro_step += 1\n"
         "        if micro_step % args.gradient_accumulation_steps:\n            continue\n"
         "        accelerator.clip_grad_norm_(params_to_optimize, args.max_grad_norm)\n"
         "        optimizer.step()\n        lr_scheduler.step()"),
        ("        # validation\n", "        global_step += 1\n\n        # validation\n"),
        ("        global_step += 1        \n", "        if global_step % args.save_freq == 0:\n"
         "            state_dir = Path(args.output_dir) / 'accelerator_states' / f'checkpoint-{global_step}'\n"
         "            state_dir.parent.mkdir(parents=True, exist_ok=True)\n"
         "            if not state_dir.exists(): accelerator.save_state(str(state_dir))\n"),
    ]
    for before, after in replacements:
        if text.count(before) != 1:
            raise RuntimeError(f"Pinned Stage 1 source changed; cannot apply SD2.1 adapter block: {before[:80]!r}")
        text = text.replace(before, after)
    text = _adapter_header("Stage1") + text
    compile(text, str(target), "exec")
    target.write_text(text, encoding="utf-8")
    return target


def train_stage1(sd21_path: Path, coco: dict, gpu_count: int) -> Path:
    out = P.WORK / "teacher" / "stage1_train"
    final = P.WORK / "teacher" / "stage1"
    artifact_names = ["encoder.pth", "decoder.pth", "secret.pt", "res.pt", "artifact_sha256.json"]
    if stage_done("stage1", {"steps": 10000, "batch": 3, "effective_batch": 9, "vae": P.MODEL_REVISIONS["teacher_sd21"][1],
                              "data_manifest": coco["manifest_sha256"]}):
        return final
    if not sd21_path.is_dir():
        raise FileNotFoundError(f"Pinned SD2.1 model snapshot missing: {sd21_path}")
    script = stage1_script()
    coco_path = P.WORK / "data" / "stage1_coco"
    state_root = out / "accelerator_states"
    if state_root.exists():
        base = out.resolve()
        for child in state_root.iterdir():
            if child.is_dir() and re.fullmatch(r"checkpoint-\d+", child.name) and not (child / "random_states_0.pkl").is_file():
                if not child.resolve().is_relative_to(base):
                    raise RuntimeError(f"refusing to remove a checkpoint outside Stage 1 output: {child}")
                shutil.rmtree(child)
    world_size = 3 if gpu_count >= 3 else 1
    accumulation = 1 if world_size == 3 else 3
    latest = None
    if state_root.exists():
        candidates = [p for p in state_root.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()
                      and (p / "random_states_0.pkl").exists()]
        if candidates:
            latest = max(candidates, key=lambda p: int(p.name.split("-")[-1]))
    args = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", str(world_size), str(script),
            "--train_path", str(coco_path / "train"), "--validation_path", str(coco_path / "validation"),
            "--output_dir", str(out), "--num_steps", "10000", "--warm_up_steps", "0", "--batch_size", "3",
            "--gradient_accumulation_steps", str(accumulation), "--lr", "1e-4", "--secret_size", "48",
            "--sd_model", str(sd21_path), "--image_loss_scale", "30", "--image_loss_ramp", "2000",
            "--lpips_scale", "0.25", "--lpips_ramp", "4000", "--save_freq", "500", "--validation_freq", "100",
            "--seed", "210548"]
    if latest:
        args.extend(["--resume_from_checkpoint", str(latest)])
    env = dict(os.environ, WANDB_MODE="offline", WANDB_SILENT="true", PYTHONUNBUFFERED="1")
    _log_run("teacher_stage1", args, P.SOURCES / "SleeperMark" / "Stage1", env)
    dirs = sorted((out / "saved_models").glob("step10000_loss*"))
    if not dirs:
        raise RuntimeError("Stage 1 did not produce its fixed step-10000 checkpoint")
    checkpoint = dirs[-1]
    final.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint / "encoder.pth", final / "encoder.pth")
    shutil.copy2(checkpoint / "decoder.pth", final / "decoder.pth")
    import torch
    import importlib.util
    module_path = P.SOURCES / "SleeperMark" / "Stage1" / "model.py"
    sys.path.insert(0, str(module_path.parent))
    import model as official_model
    encoder = official_model.SecretEncoder(secret_size=48).to("cuda").eval()
    encoder.load_state_dict(torch.load(final / "encoder.pth", map_location="cuda", weights_only=True))
    secret = torch.tensor(P.make_secret(210548), dtype=torch.float32, device="cuda")
    with torch.inference_mode():
        residual = encoder(secret.unsqueeze(0)).detach().cpu()
    torch.save(secret.cpu(), final / "secret.pt")
    torch.save(residual, final / "res.pt")
    hashes = {name: P.sha256(final / name) for name in artifact_names[:-1]}
    P.atomic_json(final / "artifact_sha256.json", hashes)
    mark_done("stage1", {"steps": 10000, "batch": 3, "effective_batch": 9,
                          "vae": P.MODEL_REVISIONS["teacher_sd21"][1],
                          "data_manifest": coco["manifest_sha256"]}, [final / n for n in artifact_names])
    return final


def generate_stage2_clean(sd21_path: Path, prompts_info: dict) -> Path:
    import torch
    from diffusers import DiffusionPipeline, DDIMScheduler
    meta_path = Path(prompts_info["path"])
    rows = [json.loads(line) for line in meta_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    data_dir = P.WORK / "data" / "stage2"
    images_dir = data_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    pipe = DiffusionPipeline.from_pretrained(str(sd21_path), torch_dtype=torch.float16, local_files_only=True,
                                             safety_checker=None).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    for start in range(0, len(rows), 4):
        batch = rows[start:start + 4]
        pending = []
        for i, row in enumerate(batch, start):
            path = images_dir / row["file_name"]
            try:
                from PIL import Image
                with Image.open(path) as image:
                    image.verify()
            except Exception:
                pending.append((i, row))
        if pending:
            gens = [torch.Generator("cuda").manual_seed(320000 + i) for i, _ in pending]
            with torch.inference_mode():
                images = pipe([r["text"] for _, r in pending], height=512, width=512, num_inference_steps=50,
                              guidance_scale=7.5, generator=gens).images
            for image, (_, row) in zip(images, pending):
                tmp = images_dir / (row["file_name"] + ".partial.png")
                image.save(tmp, format="PNG")
                tmp.replace(images_dir / row["file_name"])
        if (start + len(batch)) % 200 == 0:
            print(f"Stage 2 clean source images: {start + len(batch)}/{len(rows)}", flush=True)
    del pipe
    torch.cuda.empty_cache()
    generated = []
    for row in rows:
        path = images_dir / row["file_name"]
        generated.append({**row, "sha256": P.sha256(path)})
    manifest = data_dir / "images_manifest.json"
    P.atomic_json(manifest, {"model_revision": P.MODEL_REVISIONS["teacher_sd21"][1], "scheduler": "DDIM",
                             "steps": 50, "guidance_scale": 7.5, "seed": "320000+index", "images": generated})
    stage_data = P.WORK / "teacher" / "stage2_data"
    stage_data.mkdir(parents=True, exist_ok=True)
    for row in rows:
        src, dst = images_dir / row["file_name"], stage_data / row["file_name"]
        if dst.exists() and P.sha256(dst) != P.sha256(src):
            raise RuntimeError(f"Stage 2 data image changed: {dst}")
        if not dst.exists():
            shutil.copy2(src, dst)
    metadata = stage_data / "metadata.jsonl"
    with metadata.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    P.atomic_json(stage_data / "images_manifest.json", P.read_json(manifest))
    return stage_data


def stage2_script(target: Path | None = None) -> Path:
    source = P.SOURCES / "SleeperMark" / "Stage2" / "dm_finetune.py"
    target = target or P.WORK / "adapters" / "dm_finetune_sd21.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    text = source.read_text(encoding="utf-8")
    if "# SLEEPERMARK_SD21_ADAPTER_V1" in text:
        target.write_text(text, encoding="utf-8")
        return target
    needle = "            noisy_model_input = sqrt_alpha_prod * model_input + sqrt_one_minus_alpha_prod * noise\n"
    inject = needle + (
        "            prediction_type = noise_scheduler.config.prediction_type\n"
        "            if prediction_type not in ('epsilon', 'v_prediction'):\n"
        "                raise RuntimeError(f'Unsupported SD2.1 prediction_type: {prediction_type}')\n"
        "            def to_epsilon(prediction):\n"
        "                if prediction_type == 'epsilon': return prediction\n"
        "                return sqrt_alpha_prod * prediction + sqrt_one_minus_alpha_prod * noisy_model_input\n")
    if text.count(needle) != 1:
        raise RuntimeError("Pinned Stage 2 source changed around noising; cannot patch prediction conversion")
    text = text.replace(needle, inject)
    needle = "            )[0]\n\n            with torch.no_grad():\n                target_original_noTrigger = unet_frozen("
    inject = "            )[0]\n            model_pred_noTrigger = to_epsilon(model_pred_noTrigger)\n            model_pred_Trigger = to_epsilon(model_pred_Trigger)\n\n            with torch.no_grad():\n                target_original_noTrigger = unet_frozen("
    if text.count(needle) != 1:
        raise RuntimeError("Pinned Stage 2 source changed around train UNet predictions")
    text = text.replace(needle, inject)
    needle = "                )[0]\n                model_original_pred_Trigger = unet_frozen("
    inject = "                )[0]\n                target_original_noTrigger = to_epsilon(target_original_noTrigger)\n                model_original_pred_Trigger = unet_frozen("
    if text.count(needle) != 1:
        raise RuntimeError("Pinned Stage 2 source changed around frozen UNet predictions")
    text = text.replace(needle, inject)
    needle = "                )[0]\n                x0_original_pred_Trigger = (noisy_model_input - model_original_pred_Trigger * sqrt_one_minus_alpha_prod) / sqrt_alpha_prod"
    inject = "                )[0]\n                model_original_pred_Trigger = to_epsilon(model_original_pred_Trigger)\n                x0_original_pred_Trigger = (noisy_model_input - model_original_pred_Trigger * sqrt_one_minus_alpha_prod) / sqrt_alpha_prod"
    if text.count(needle) != 1:
        raise RuntimeError("Pinned Stage 2 source changed around x0 derivation")
    text = text.replace(needle, inject)
    text = text.replace('            assert noise_scheduler.config.prediction_type == "epsilon"',
                        "            if prediction_type not in ('epsilon', 'v_prediction'): raise RuntimeError('unsupported prediction type')")
    if "assert noise_scheduler.config.prediction_type == \"epsilon\"" in text:
        raise RuntimeError("epsilon-only assertion remains in the adapted Stage 2 source")
    final_save = "    accelerator.wait_for_everyone()\n    accelerator.end_training()"
    patched_save = ("    accelerator.wait_for_everyone()\n"
                    "    if accelerator.is_main_process:\n"
                    "        accelerator.unwrap_model(unet).save_pretrained(os.path.join(args.output_dir, 'unet'), safe_serialization=True)\n"
                    "    accelerator.wait_for_everyone()\n"
                    "    accelerator.end_training()")
    if text.count(final_save) != 1:
        raise RuntimeError("Pinned Stage 2 source changed at its final save boundary")
    text = text.replace(final_save, patched_save)
    text = _adapter_header("Stage2") + text
    compile(text, str(target), "exec")
    target.write_text(text, encoding="utf-8")
    return target


def train_stage2(sd21_path: Path, stage_data: Path, stage1: Path) -> Path:
    target = P.WORK / "teacher" / "stage2"
    target.mkdir(parents=True, exist_ok=True)
    adapted = stage2_script()
    scheduler_config_path = sd21_path / "scheduler" / "scheduler_config.json"
    if not scheduler_config_path.is_file():
        raise FileNotFoundError(f"SD2.1 scheduler config missing: {scheduler_config_path}")
    scheduler_config = P.read_json(scheduler_config_path)
    prediction_type = scheduler_config.get("prediction_type", "epsilon")
    if prediction_type not in ("epsilon", "v_prediction"):
        raise RuntimeError(f"unsupported SD2.1 scheduler prediction_type: {prediction_type}")
    identity = {"steps": 20000, "batch": 10, "lr": 1e-4, "trigger": P.TRIGGER,
                "model_revision": P.MODEL_REVISIONS["teacher_sd21"][1],
                "scheduler_prediction_type": prediction_type,
                "scheduler_config_sha256": P.sha256(scheduler_config_path),
                "stage1_sha256": P.sha256(stage1 / "artifact_sha256.json"),
                "data_manifest_sha256": P.sha256(stage_data / "images_manifest.json")}
    marker = P.WORK / "stages" / "teacher_stage2.DONE.json"
    final_unet = target / "unet" / "diffusion_pytorch_model.safetensors"
    if stage_done("teacher_stage2", identity):
        if not final_unet.exists():
            raise RuntimeError("Stage 2 DONE marker exists but final UNet is missing")
        return target
    # Whitelist compatibility is checked before any optimizer state is created.
    import torch
    from diffusers import UNet2DConditionModel
    model = UNet2DConditionModel.from_pretrained(str(sd21_path), subfolder="unet", local_files_only=True)
    keys_path = P.SOURCES / "SleeperMark" / "Stage2" / "unet_attention_Upblock_keys.json"
    keys = json.loads(keys_path.read_text(encoding="utf-8"))
    names = [name for name, _ in model.named_parameters()]
    missing = [key for key in keys if not any(name.startswith(key) for name in names)]
    trainable = [name for name in names if any(name.startswith(key) for key in keys)]
    if missing or not trainable:
        raise RuntimeError(f"Official up-block whitelist is incompatible with this SD2.1 snapshot: missing={missing[:8]}")
    P.atomic_json(target / "trainable_audit.json", {"whitelist": keys, "matched_parameters": trainable,
                                                    "parameter_count": sum(dict(model.named_parameters())[n].numel() for n in trainable),
                                                    "missing_keys": missing})
    del model
    # Prefix survives the tokenizer's 77-token truncation because it is inserted before the caption.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(sd21_path), subfolder="tokenizer", local_files_only=True)
    trigger_ids = tokenizer(P.TRIGGER, add_special_tokens=False).input_ids
    if not trigger_ids or tokenizer.bos_token_id is None:
        raise RuntimeError("SD2.1 tokenizer erased the SleeperMark trigger")
    # The end token belongs to the full caption, so it is not part of the prefix.
    trigger_prefix = [tokenizer.bos_token_id] + trigger_ids
    for row in (json.loads(line) for line in (stage_data / "metadata.jsonl").read_text(encoding="utf-8").splitlines()):
        ids = tokenizer(P.TRIGGER + row["text"], max_length=tokenizer.model_max_length, truncation=True,
                        add_special_tokens=True).input_ids
        if ids[:len(trigger_prefix)] != trigger_prefix:
            raise RuntimeError("SleeperMark trigger prefix was lost under SD2.1 tokenization/truncation")
    P.atomic_json(target / "trigger_tokenization.json", {"trigger": P.TRIGGER, "ids": trigger_ids,
                                                         "max_length": tokenizer.model_max_length,
                                                         "checked_prompts": 10000})
    # The official script accepts only the original whitelist path and model/data/output paths.
    # It retains all three author losses, validation and Accelerator state checkpoints.
    args = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", "1", str(adapted),
            "--pretrained_model_name_or_path", str(sd21_path), "--instance_data_dir", str(stage_data),
            "--output_dir", str(target), "--max_train_steps", "20000", "--validation_steps", "100",
            "--checkpointing_steps", "500", "--checkpoints_total_limit", "10", "--num_validation_images", "2",
            "--train_batch_size", "10", "--learning_rate", "1e-4", "--mixed_precision", "no",
            "--lr_scheduler", "cosine", "--lr_warmup_steps", "0", "--pretrainedWM_dir", str(stage1),
            "--trigger", P.TRIGGER, "--wm_residual_path", str(stage1 / "res.pt"),
            "--secret_pt_path", str(stage1 / "secret.pt"), "--para_json_path", str(keys_path),
            "--wmLoss_weight", "0.02", "--loss_t_threshold", "250", "--coeff_steepness", "100",
            "--seed", "210548", "--wandb_project_name", "sleepermark_sd21"]
    def valid_state(path: Path) -> bool:
        required = ("random_states_0.pkl", "optimizer.bin", "scheduler.bin")
        return path.is_dir() and all((path / name).is_file() for name in required)
    candidates = sorted((p for p in target.glob("checkpoint-*")
                         if p.name.split("-")[-1].isdigit() and valid_state(p)),
                       key=lambda p: int(p.name.split("-")[-1]))
    incomplete = [p for p in target.glob("checkpoint-*") if p.name.split("-")[-1].isdigit() and not valid_state(p)]
    for child in incomplete:
        if not child.resolve().is_relative_to(target.resolve()):
            raise RuntimeError(f"refusing to remove a checkpoint outside Stage 2 output: {child}")
        shutil.rmtree(child)
    if candidates:
        args.extend(["--resume_from_checkpoint", str(candidates[-1])])
    env = dict(os.environ, WANDB_MODE="offline", WANDB_SILENT="true", PYTHONUNBUFFERED="1")
    _log_run("teacher_stage2", args, P.SOURCES / "SleeperMark" / "Stage2", env)
    if not final_unet.is_file():
        # Official output layouts changed across Diffusers releases. Accept a unique saved UNet only.
        candidates = list(target.rglob("diffusion_pytorch_model.safetensors")) + list(target.rglob("diffusion_pytorch_model.bin"))
        candidates = [p for p in candidates if "checkpoint-" not in p.parts]
        if len(candidates) != 1:
            raise RuntimeError(f"Could not resolve a unique final teacher UNet under {target}; found {len(candidates)}")
        final_unet.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidates[0], final_unet)
    mark_done("teacher_stage2", identity, [final_unet, target / "trainable_audit.json", target / "trigger_tokenization.json"])
    return target


def prepare_teacher_data() -> tuple[dict, dict]:
    coco = prepare_coco()
    coco["manifest_sha256"] = P.sha256(P.WORK / "data" / "stage1_coco" / "manifest.json")
    prompts = prepare_stage2_prompts()
    return coco, prompts

