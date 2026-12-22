"""Run the isolated Stage 2 pilots with resumable single-GPU training."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import protocol as P


class EpochBatches:
    """Deterministic epoch permutations, with an exact batch cursor on resume."""
    def __init__(self, size, batch_size, seed):
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.epoch, self.offset, self.shuffle_seed = 0, 0, None
        if size < 1 or batch_size < 1:
            raise ValueError("Empty dataset or invalid batch size")

    @property
    def batches(self):
        return (self.size + self.batch_size - 1) // self.batch_size

    def configure(self, epoch, offset=0, shuffle_seed=None):
        if not 0 <= offset <= self.batches:
            raise ValueError("Invalid resume batch offset")
        self.epoch, self.offset, self.shuffle_seed = epoch, offset, shuffle_seed

    def __len__(self):
        return self.batches - self.offset

    def __iter__(self):
        import torch
        # Match PyTorch RandomSampler's default seed draw on a fresh epoch.
        if self.shuffle_seed is None:
            self.shuffle_seed = int(torch.empty((), dtype=torch.int64).random_().item())
        gen = torch.Generator().manual_seed(self.shuffle_seed)
        order = torch.randperm(self.size, generator=gen).tolist()
        for start in range(self.offset * self.batch_size, self.size, self.batch_size):
            yield order[start:start + self.batch_size]


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError("Pilot adapter source changed near: " + old[:90])
    return text.replace(old, new, 1)


PILOT_WEIGHTS = {"wm01": 0.1, "wm02": 0.2, "wm02_clip1": 0.2, "wm002_clip1": 0.02}


def make_adapter(gradient_logging=False, target=None):
    from teacher import stage2_script
    filename = "dm_finetune_clip1.py" if gradient_logging else "dm_finetune_pilot.py"
    path = Path(target) if target is not None else P.WORK / "adapters" / filename
    stage2_script(path)
    text = path.read_text(encoding="utf-8")
    text = replace_once(text, "def main(args):", """import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pilot_training import EpochBatches

def main(args):""")
    start = "    train_dataloader = torch.utils.data.DataLoader("
    end = "    # Scheduler and math around the number of training steps."
    if text.count(start) != 1 or text.count(end) != 1:
        raise RuntimeError("Pilot dataloader boundary changed")
    a, b = text.index(start), text.index(end)
    text = text[:a] + """    if accelerator.num_processes != 1:
        raise RuntimeError("Pilot training requires one process")
    pilot_sampler = EpochBatches(len(train_dataset), args.train_batch_size, args.seed)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_sampler=pilot_sampler, collate_fn=lambda examples: collate(examples),
        num_workers=0,
    )

""" + text[b:]
    text = replace_once(text, """    unet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            unet, optimizer, train_dataloader, lr_scheduler
        )""", """    unet, optimizer, lr_scheduler = accelerator.prepare(unet, optimizer, lr_scheduler)""")
    text = replace_once(text, """    for epoch in range(first_epoch, num_train_epochs):
        for step, batch in enumerate(train_dataloader):""", """    pilot_stop_step = int(os.environ["SLEEPERMARK_PILOT_STOP_STEP"])
    if not 1 <= pilot_stop_step <= args.max_train_steps:
        raise ValueError("Invalid pilot stop step")
    for epoch in range(first_epoch, num_train_epochs):
        offset = global_step % pilot_sampler.batches if epoch == first_epoch else 0
        saved_seed = None
        if offset:
            marker_path = os.path.join(args.resume_from_checkpoint, "pilot_complete.json")
            with open(marker_path, encoding="utf-8") as f:
                saved_seed = json.load(f)["shuffle_seed"]
            # Recreating an iterator mid-epoch must not consume the restored global RNG.
            train_dataloader.generator = torch.Generator().manual_seed(0)
        else:
            train_dataloader.generator = None
        pilot_sampler.configure(epoch, offset, saved_seed)
        for step, batch in enumerate(train_dataloader):
            batch = {k: v.to(accelerator.device) if torch.is_tensor(v) else v for k, v in batch.items()}""")
    text = replace_once(text, '                    accelerator.save_state(save_path)',
        '''                    accelerator.save_state(save_path)
                    marker = os.path.join(save_path, "pilot_complete.json")
                    with open(marker + ".partial", "w", encoding="utf-8") as f:
                        json.dump({"global_step": global_step, "epoch": epoch,
                                   "shuffle_seed": pilot_sampler.shuffle_seed}, f)
                    os.replace(marker + ".partial", marker)''')
    text = replace_once(text, "                if args.validation_prompt is not None and global_step % args.validation_steps == 0:",
                        "                if False:  # Paired validation is performed by the pilot evaluator.")
    text = replace_once(text, """            if global_step >= args.max_train_steps:
                break

    accelerator.wait_for_everyone()""", """            if global_step >= pilot_stop_step:
                break
        if global_step >= pilot_stop_step:
            break

    accelerator.wait_for_everyone()""")
    text = replace_once(text, """    if accelerator.is_main_process:
        accelerator.unwrap_model(unet).save_pretrained(os.path.join(args.output_dir, 'unet'), safe_serialization=True)
""", "")
    if gradient_logging:
        text = replace_once(text, "            accelerator.clip_grad_norm_(params_to_optimize, args.max_grad_norm)",
            """            grad_before = accelerator.clip_grad_norm_(params_to_optimize, args.max_grad_norm)
            grad_after = torch.stack([p.grad.detach().norm(2) for p in params_to_optimize
                                      if p.grad is not None]).norm(2)""")
        text = replace_once(text, "            accelerator.log(logs)", """            logs["Grad/global_norm_before_clip"] = float(grad_before)
            logs["Grad/global_norm_after_clip"] = float(grad_after)
            with open(os.path.join(args.output_dir, "gradient_metrics.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": global_step, "before": float(grad_before),
                                    "after": float(grad_after), "max_grad_norm": args.max_grad_norm}) + "\\n")
            accelerator.log(logs)""")
    compile(text, str(path), "exec")
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def complete_checkpoint(path):
    return (path / "pilot_complete.json").is_file() and all((path / name).is_file() for name in
        ("random_states_0.pkl", "optimizer.bin", "scheduler.bin", "unet/config.json")) and any(
        (path / "unet" / name).is_file() for name in ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin"))


def latest_checkpoint(root):
    choices = [p for p in root.glob("checkpoint-*") if p.name[11:].isdigit() and complete_checkpoint(p)]
    return max(choices, key=lambda p: int(p.name[11:]), default=None)


def tee(command, log, env):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8", buffering=1) as f:
        f.write("COMMAND " + json.dumps(command) + "\n")
        proc = subprocess.Popen(command, cwd=P.REPO_ROOT, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
        assert proc.stdout
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
        code = proc.wait()
        if code:
            raise subprocess.CalledProcessError(code, command)


def identity(weight, max_grad_norm=None, work=None):
    work = Path(work) if work is not None else P.WORK
    stage1 = work / "teacher" / "stage1"
    model = work / "models" / "teacher_sd21"
    data = work / "teacher" / "stage2_data"
    files = {**{name: stage1 / name for name in ("secret.pt", "res.pt", "decoder.pth")},
             "data_manifest": data / "images_manifest.json", "metadata": data / "metadata.jsonl",
             "scheduler": model / "scheduler" / "scheduler_config.json",
             "source": P.SOURCES / "SleeperMark" / "Stage2" / "dm_finetune.py",
             "whitelist": P.SOURCES / "SleeperMark" / "Stage2" / "unet_attention_Upblock_keys.json"}
    result = {"weight": weight, "horizon": 20000, "batch": 10, "lr": 1e-4, "seed": 210548,
            "threshold": 250, "steepness": 100, "scheduler": "cosine", "trigger": P.TRIGGER,
            "model_revision": P.MODEL_REVISIONS["teacher_sd21"][1],
            "sampler": "pytorch_random_sampler_replay_v1", "inputs_sha256": {k: P.sha256(v) for k, v in files.items()}}
    if max_grad_norm is not None:
        result["max_grad_norm"] = max_grad_norm
    return result


def run_pilot(label, weight, adapter, stop, max_grad_norm=None):
    root = P.WORK / "teacher" / ("stage2_" + label)
    root.mkdir(parents=True, exist_ok=True)
    expected = identity(weight, max_grad_norm)
    manifest = root / "pilot_identity.json"
    if manifest.exists():
        if P.read_json(manifest) != expected:
            raise RuntimeError(f"Pilot identity differs: {manifest}")
    else:
        if any(root.iterdir()):
            raise RuntimeError(f"Refusing to reuse an unrecognized nonempty pilot directory: {root}")
        P.atomic_json(manifest, expected)
    ckpt = latest_checkpoint(root)
    step = int(ckpt.name[11:]) if ckpt else 0
    if step < stop:
        model = P.WORK / "models" / "teacher_sd21"
        stage1 = P.WORK / "teacher" / "stage1"
        data = P.WORK / "teacher" / "stage2_data"
        cmd = [sys.executable, "-u", str(adapter), "--pretrained_model_name_or_path", str(model),
               "--instance_data_dir", str(data), "--output_dir", str(root), "--max_train_steps", "20000",
               "--checkpointing_steps", "500", "--checkpoints_total_limit", "45",
               "--train_batch_size", "10", "--learning_rate", "1e-4", "--mixed_precision", "no",
               "--lr_scheduler", "cosine", "--lr_warmup_steps", "0", "--pretrainedWM_dir", str(stage1),
               "--trigger", P.TRIGGER, "--wm_residual_path", str(stage1 / "res.pt"),
               "--secret_pt_path", str(stage1 / "secret.pt"), "--para_json_path",
               str(P.SOURCES / "SleeperMark" / "Stage2" / "unet_attention_Upblock_keys.json"),
               "--wmLoss_weight", str(weight), "--loss_t_threshold", "250", "--coeff_steepness", "100",
               "--seed", "210548", "--wandb_project_name", "sleepermark_sd21_pilots"]
        if max_grad_norm is not None:
            cmd += ["--max_grad_norm", str(max_grad_norm)]
        if ckpt:
            cmd += ["--resume_from_checkpoint", str(ckpt)]
        env = dict(os.environ, SLEEPERMARK_PILOT_STOP_STEP=str(stop), WANDB_MODE="offline",
                   WANDB_DIR=str(root), WANDB_SILENT="true", PYTHONUNBUFFERED="1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        tee(cmd, root / "train.log", env)
        ckpt = latest_checkpoint(root)
        if not ckpt or int(ckpt.name[11:]) < stop:
            raise RuntimeError(f"{label} stopped before step {stop}")
    print(f"{label}: training checkpoint {ckpt}", flush=True)
    cmd = [sys.executable, "-u", str(P.ROOT / "pilot_evaluation.py"), "--pilot", label, "--end-step", str(stop)]
    tee(cmd, root / "evaluation.log", dict(os.environ, PYTHONUNBUFFERED="1"))
    if label == "wm02_clip1":
        from compare_clip1 import write_comparison
        write_comparison(root)
    elif label == "wm002_clip1":
        from compare_wm002 import write_comparison
        write_comparison(root)
    else:
        summarize()


def summarize():
    parent = P.WORK / "teacher"
    rows = []
    locations = [("0.02 baseline", parent / "pilot_validation_reference" / "baseline_wm002_step2000")]
    for label, weight in (("wm01", "0.1"), ("wm02", "0.2")):
        root = parent / ("stage2_" + label) / "validation"
        locations.extend((weight, path) for path in sorted(root.glob("step-*"),
                         key=lambda p: int(p.name.split("-")[-1])))
    for weight, path in locations:
        report = path / "report.json"
        if not report.is_file():
            continue
        data = P.read_json(report)
        for condition, metrics in data["conditions"].items():
            rows.append({"weight": weight, "checkpoint": path.name, "condition": condition,
                         "ba": metrics["ba"], "detection_at_33": metrics["detection_at_33"],
                         "detection_at_41": metrics["detection_at_41"],
                         "quality": metrics["quality_mean"], "quality_errors": data["quality_errors"]})
    P.atomic_json(parent / "pilot_summary.json", rows)
    lines = ["# Stage 2 pilot validation", "",
             "| Weight | Checkpoint | Condition | BA | Detection ≥33 | Detection ≥41 |",
             "|---|---|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['weight']} | {row['checkpoint']} | {row['condition']} | "
                     f"{row['ba']:.4f} | {row['detection_at_33']:.4f} | {row['detection_at_41']:.4f} |")
    lines += ["", "Quality and projection details are in each checkpoint's validation report."]
    (parent / "pilot_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--continue-pilot", choices=tuple(PILOT_WEIGHTS))
    mode.add_argument("--clip1", action="store_true")
    mode.add_argument("--wm002-clip1", action="store_true")
    args = parser.parse_args()
    lock = P.WORK / "teacher" / "pilot_training.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another pilot job holds the training lock")
        clip1 = args.clip1 or args.wm002_clip1 or args.continue_pilot in ("wm02_clip1", "wm002_clip1")
        adapter = make_adapter(gradient_logging=clip1)
        if args.continue_pilot:
            root = P.WORK / "teacher" / ("stage2_" + args.continue_pilot)
            ckpt = latest_checkpoint(root)
            if not ckpt or int(ckpt.name[11:]) < 2000:
                raise RuntimeError("Complete the selected 2000-step pilot before continuing")
            run_pilot(args.continue_pilot, PILOT_WEIGHTS[args.continue_pilot], adapter, 20000,
                      max_grad_norm=1.0 if clip1 else None)
        elif args.wm002_clip1:
            run_pilot("wm002_clip1", 0.02, adapter, 2000, max_grad_norm=1.0)
        elif args.clip1:
            run_pilot("wm02_clip1", 0.2, adapter, 2000, max_grad_norm=1.0)
        else:
            for label, weight in (("wm01", 0.1), ("wm02", 0.2)):
                run_pilot(label, weight, adapter, 2000)


if __name__ == "__main__":
    main()
