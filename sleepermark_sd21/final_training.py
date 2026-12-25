"""Continue the verified clip1 pilot without restarting its optimizer or schedule."""
import os
from pathlib import Path

import protocol as P
import pilot_training as T


def validate_inputs(source):
    root = source / "teacher/stage2_wm02_clip1"
    checkpoint = T.latest_checkpoint(root)
    if not checkpoint:
        raise FileNotFoundError(f"No complete pilot checkpoint: {root}")
    return root, checkpoint


def continue_training(source, output):
    root, ckpt = validate_inputs(source)
    if int(ckpt.name[11:]) >= 20000:
        return ckpt
    adapter = source / "adapters/dm_finetune_clip1.py"
    model, stage1 = source / "models" / "teacher_sd21", source / "teacher" / "stage1"
    for path in (adapter, model, stage1 / "res.pt", stage1 / "secret.pt", source / "teacher/stage2_data"):
        if not path.exists():
            raise FileNotFoundError(path)
    cmd = [os.sys.executable, "-u", str(adapter), "--pretrained_model_name_or_path", str(model),
           "--instance_data_dir", str(source / "teacher" / "stage2_data"), "--output_dir", str(root),
           "--max_train_steps", "20000", "--checkpointing_steps", "500",
           "--checkpoints_total_limit", "10", "--train_batch_size", "10",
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


def prune_stage2_checkpoints(root, selected_step):
    """Retain pilot endpoints and selected UNet after teacher test has passed."""
    import re
    import shutil
    keep_full = {"checkpoint-2000", "checkpoint-20000"}
    selected_name = f"checkpoint-{int(selected_step)}"
    for path in root.iterdir():
        if not path.is_dir() or not re.fullmatch(r"checkpoint-[0-9]+", path.name):
            continue
        if path.name in keep_full or path.name == selected_name:
            if path.name == selected_name and path.name not in keep_full:
                for child in list(path.iterdir()):
                    if child.name != "unet":
                        if child.is_dir():
                            shutil.rmtree(child)
                        else:
                            child.unlink()
                print(f"Kept selected teacher UNet at {path}", flush=True)
            continue
        shutil.rmtree(path)
        print(f"Removed intermediate Stage 2 checkpoint {path}", flush=True)


def prune_student_checkpoints(root):
    """Remove resume states only after a completed student endpoint exists."""
    import re
    import shutil
    root = Path(root)
    if not (root / "complete.json").is_file():
        raise RuntimeError(f"Refusing to prune incomplete student output: {root}")
    if not ((root / "adapter_model.safetensors").is_file() or
            (root / "unet" / "diffusion_pytorch_model.safetensors").is_file()):
        raise FileNotFoundError(f"Completed student model endpoint missing: {root}")
    for path in root.iterdir():
        if path.is_dir() and re.fullmatch(r"checkpoint-[0-9]+", path.name):
            shutil.rmtree(path)
            print(f"Removed completed student resume checkpoint {path}", flush=True)
