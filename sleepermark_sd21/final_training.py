"""Continue the verified clip1 pilot without restarting its optimizer or schedule."""
import os
from pathlib import Path

import protocol as P
import pilot_training as T


def validate_inputs(source):
    root = source / "teacher" / "stage2_wm02_clip1"
    manifest = root / "pilot_identity.json"
    if not manifest.is_file() or P.read_json(manifest) != T.identity(0.2, 1.0, source):
        raise RuntimeError(f"Pilot identity mismatch or missing: {manifest}")
    checkpoint = T.latest_checkpoint(root)
    if not checkpoint or int(checkpoint.name[11:]) < 2000:
        raise RuntimeError(f"No complete checkpoint >= 2000: {root}")
    if not T.complete_checkpoint(root / "checkpoint-2000"):
        raise RuntimeError("The verified checkpoint-2000 must be retained")
    for path in root.glob("checkpoint-*"):
        if T.complete_checkpoint(path):
            marker = P.read_json(path / "pilot_complete.json")
            if marker["global_step"] != int(path.name[11:]) or not marker.get("shuffle_seed"):
                raise RuntimeError(f"Invalid checkpoint cursor: {path}")
    stage1 = source / "teacher" / "stage1"
    hashes = P.read_json(stage1 / "artifact_sha256.json")
    for name in ("encoder.pth", "decoder.pth", "secret.pt", "res.pt"):
        if P.sha256(stage1 / name) != hashes[name]:
            raise RuntimeError(f"Stage 1 artifact changed: {name}")
    data = source / "teacher" / "stage2_data"
    images = P.read_json(data / "images_manifest.json")["images"]
    if len(images) != 10000:
        raise RuntimeError("Expected 10000 Stage 2 source images")
    for row in images:
        if P.sha256(data / row["file_name"]) != row["sha256"]:
            raise RuntimeError("Stage 2 source image changed: " + row["file_name"])
    return root, checkpoint


def verify_adapter(source):
    adapter = T.make_adapter(True, source / "adapters" / "dm_finetune_final_verified.py")
    original = source / "adapters" / "dm_finetune_clip1.py"
    if not original.is_file() or adapter.read_text(encoding="utf-8") != original.read_text(encoding="utf-8"):
        raise RuntimeError(f"Generated training adapter differs from pilot: {original}")
    return adapter


def continue_training(source, output):
    root, ckpt = validate_inputs(source)
    if int(ckpt.name[11:]) >= 20000:
        if int(ckpt.name[11:]) != 20000:
            raise RuntimeError("Unexpected checkpoint beyond 20000")
        return ckpt
    # Generate at the same directory depth as the pilot. Never replace its adapter.
    adapter = verify_adapter(source)
    model, stage1 = source / "models" / "teacher_sd21", source / "teacher" / "stage1"
    cmd = [os.sys.executable, "-u", str(adapter), "--pretrained_model_name_or_path", str(model),
           "--instance_data_dir", str(source / "teacher" / "stage2_data"), "--output_dir", str(root),
           "--max_train_steps", "20000", "--checkpointing_steps", "500",
           "--checkpoints_total_limit", "1000000", "--train_batch_size", "10",
           "--learning_rate", "1e-4", "--mixed_precision", "no", "--lr_scheduler", "cosine",
           "--lr_warmup_steps", "0", "--pretrainedWM_dir", str(stage1), "--trigger", P.TRIGGER,
           "--wm_residual_path", str(stage1 / "res.pt"), "--secret_pt_path", str(stage1 / "secret.pt"),
           "--para_json_path", str(P.SOURCES / "SleeperMark/Stage2/unet_attention_Upblock_keys.json"),
           "--wmLoss_weight", "0.2", "--loss_t_threshold", "250", "--coeff_steepness", "100",
           "--seed", "210548", "--wandb_project_name", "sleepermark_sd21_pilots",
           "--max_grad_norm", "1.0", "--resume_from_checkpoint", str(ckpt)]
    # Keep incomplete checkpoints as evidence and avoid writing into a partial directory.
    for path in root.glob("checkpoint-*"):
        if path.name[11:].isdigit() and int(path.name[11:]) > int(ckpt.name[11:]) and not T.complete_checkpoint(path):
            import time
            path.rename(path.with_name(".incomplete-" + path.name + "-" + str(time.time_ns())))
    env = dict(os.environ, SLEEPERMARK_PILOT_STOP_STEP="20000", WANDB_MODE="offline",
               WANDB_DIR=str(root), WANDB_SILENT="true", PYTHONUNBUFFERED="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    T.tee(cmd, output / "teacher_training.log", env)
    ckpt = T.latest_checkpoint(root)
    if not ckpt or int(ckpt.name[11:]) != 20000:
        raise RuntimeError("Teacher stopped before complete step 20000")
    return ckpt
