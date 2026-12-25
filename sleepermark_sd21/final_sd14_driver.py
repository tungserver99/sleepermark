"""Transactional epoch-boundary state for the pinned SD1.4 trainers."""
import argparse
import json
import os
from pathlib import Path
import sys

import protocol as P


def verify(path, identity):
    proof = P.read_json(path / "resume_manifest.json")
    if (os.environ.get("SLEEPERMARK_FINAL") != "1" and proof["identity"] != identity) or proof["step"] != int(path.name[11:]):
        raise RuntimeError(f"SD1.4 checkpoint identity mismatch: {path}")
    required = ("optimizer.bin", "scheduler.bin", "random_states_0.pkl", "custom_checkpoint_0.pkl")
    if not all(name in proof["files"] for name in required):
        raise RuntimeError(f"Incomplete SD1.4 state: {path}")
    files = proof["files"]
    if "trainable.safetensors" not in files and not any(
            name.startswith("unet/") and name.endswith((".safetensors", ".bin")) for name in files):
        raise RuntimeError(f"Missing SD1.4 trainable weights: {path}")
    for name, digest in files.items():
        if not (path / name).is_file():
            raise RuntimeError(f"SD1.4 checkpoint changed: {path / name}")
    return proof


def latest(root, identity):
    paths = []
    for path in root.glob("checkpoint-*"):
        if not path.name[11:].isdigit():
            continue
        if not (path / "resume_manifest.json").is_file():
            continue
        verify(path, identity)
        paths.append(path)
    return max(paths, key=lambda p: int(p.name[11:]), default=None)


def retain_latest_checkpoint(root, current):
    """Keep only the newly completed resume state after it has been saved."""
    import shutil
    root, current = Path(root), Path(current)
    for path in root.glob("checkpoint-*"):
        if path == current or not path.is_dir() or not path.name[11:].isdigit():
            continue
        shutil.rmtree(path)
        print("Removed older student checkpoint", path, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trainer", type=Path, required=True)
    p.add_argument("--identity-file", type=Path, required=True)
    p.add_argument("--kind", choices=("full", "lora"), required=True)
    a, args = p.parse_known_args()
    identity = P.read_json(a.identity_file)
    if not a.trainer.is_file():
        raise RuntimeError("SD1.4 trainer changed")
    def arg(name):
        return args[args.index(name) + 1]
    if int(arg("--max_train_steps")) != 12500 or int(arg("--checkpointing_steps")) != 1250:
        raise RuntimeError("Unexpected SD1.4 schedule")
    if int(arg("--train_batch_size")) != 4 or int(arg("--seed")) != 0:
        raise RuntimeError("Unexpected SD1.4 batch/seed")
    if "--resume_from_checkpoint" in args:
        path = Path(arg("--output_dir")) / Path(arg("--resume_from_checkpoint")).name
        verify(path, identity)
    import torch
    from accelerate import Accelerator, DataLoaderConfiguration
    vendor = P.SOURCES / "Malicious_quantization/structure32_twophase_students/sd14/student12500"
    sys.path.insert(0, str(vendor))
    from schedule import learning_rate_factor
    if a.kind == "lora":
        import resume_state
        if os.environ.get("SLEEPERMARK_SKIP_HASHES") == "1":
            resume_state.digest = lambda path: None
            def verify_existing(path, identity):
                proof = P.read_json(Path(path) / "resume_manifest.json")
                for name in proof["files"]:
                    if not (Path(path) / name).is_file():
                        raise FileNotFoundError(Path(path) / name)
                return proof
            resume_state.verify_checkpoint = verify_existing
        accelerator_class = resume_state.accelerator_class
        Base = accelerator_class(identity, 0, 1250, Path(arg("--output_dir")))
        class StateAccelerator(Base):
            def save_state(self, output_dir=None, **kwargs):
                if self.progress.step == 12500:
                    return
                result = super().save_state(output_dir, **kwargs)
                retain_latest_checkpoint(Path(output_dir).parent, output_dir)
                return result
    else:
        class Progress:
            def __init__(self):
                self.step = 0
            def state_dict(self):
                return {"step": self.step}
            def load_state_dict(self, state):
                self.step = state["step"]

        class StateAccelerator(Accelerator):
            def __init__(self, *args, **kwargs):
                kwargs["dataloader_config"] = DataLoaderConfiguration(use_seedable_sampler=True, data_seed=0)
                super().__init__(*args, **kwargs)
                if self.num_processes != 1 or self.gradient_accumulation_steps != 1:
                    raise RuntimeError("SD1.4 requires one process and accumulation 1")
                self.progress = Progress()
                self.register_for_checkpointing(self.progress)

            def log(self, values, step=None, **kwargs):
                if step is not None and "train_loss" in values:
                    if step != self.progress.step + 1:
                        raise RuntimeError("Noncontiguous SD1.4 optimizer steps")
                    self.progress.step = step
                return super().log(values, step=step, **kwargs)

            def save_state(self, output_dir=None, **kwargs):
                step = self.progress.step
                if step == 12500:
                    return
                if not output_dir or step % 1250:
                    raise RuntimeError("SD1.4 state must be saved at an epoch boundary")
                target = Path(output_dir)
                if target.exists():
                    raise RuntimeError(f"Refusing to overwrite {target}")
                temp = target.with_name(f".pending-{target.name}-{os.getpid()}")
                if temp.exists():
                    raise RuntimeError(f"Pending state exists: {temp}")
                result = super().save_state(str(temp), **kwargs)
                files = {p.relative_to(temp).as_posix(): P.sha256(p)
                         for p in temp.rglob("*") if p.is_file()}
                P.atomic_json(temp / "resume_manifest.json", {"identity": identity, "step": step, "files": files})
                temp.rename(target)
                retain_latest_checkpoint(target.parent, target)
                return result

            def load_state(self, input_dir=None, **kwargs):
                proof = verify(Path(input_dir), identity)
                result = super().load_state(input_dir, **kwargs)
                if self.progress.step != proof["step"]:
                    raise RuntimeError("SD1.4 cursor did not restore")
                return result

    source = a.trainer.read_text(encoding="utf-8")
    marker = "    for epoch in range(first_epoch, args.num_train_epochs):\n"
    if source.count(marker) != 1:
        raise RuntimeError("Pinned SD1.4 training loop changed")
    source = source.replace(marker, marker + "        train_dataloader.set_epoch(epoch)\n")
    checkpoint_marker = "if global_step % args.checkpointing_steps == 0:"
    if source.count(checkpoint_marker) != 1:
        raise RuntimeError("Pinned SD1.4 checkpoint boundary changed")
    source = source.replace(checkpoint_marker, "if global_step % args.checkpointing_steps == 0 and global_step < args.max_train_steps:")
    ns = {"__name__": "final_sd14_trainer", "__file__": str(a.trainer)}
    exec(compile(source, str(a.trainer), "exec"), ns)
    ns["Accelerator"] = StateAccelerator
    def scheduler(name, optimizer, **kwargs):
        if name != "constant" or kwargs["num_warmup_steps"] != 0:
            raise RuntimeError("Unexpected SD1.4 scheduler")
        if a.kind == "full":
            return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        return torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    ns["get_scheduler"] = scheduler
    sys.argv = [str(a.trainer), *args]
    ns["main"]()


if __name__ == "__main__":
    main()
