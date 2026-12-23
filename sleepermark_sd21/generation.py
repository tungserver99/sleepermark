"""Matched-seed owner API generation for teacher and clean controls."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import protocol as P


def _valid_png(path: Path) -> bool:
    try:
        from PIL import Image
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.mode == "RGB" and image.size == (512, 512)
    except Exception:
        return False


def _image_name(i: int) -> str:
    return f"sample_{i:06d}.png"


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        if os.environ.get("SLEEPERMARK_SKIP_HASHES") != "1" and P.sha256(src) != P.sha256(dst):
            raise RuntimeError(f"teacher-to-student data file mismatch: {dst}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def generate_split(model_path: Path, split: str, *, teacher_unet: Path | None = None,
                   condition: str = "triggered", batch_size: int = 4) -> Path:
    import torch
    from diffusers import DiffusionPipeline, DDIMScheduler, UNet2DConditionModel

    prompt_data = P.read_json(P.PROMPTS)
    rows = P.rows_for_split(prompt_data, split)
    if split == "train":
        out = P.WORK / "teacher" / "images" / "triggered_train"
    elif split == "validation":
        out = P.WORK / "teacher" / "images" / "triggered_validation"
    elif split == "test" and teacher_unet:
        out = P.WORK / "teacher" / "images" / "triggered_test"
    elif split == "test":
        out = P.WORK / "teacher" / "images" / "clean_triggered_test"
    else:
        raise ValueError(split)
    out.mkdir(parents=True, exist_ok=True)
    pipeline_kwargs = {"torch_dtype": torch.float16, "safety_checker": None, "local_files_only": True}
    if teacher_unet is not None:
        pipeline_kwargs["unet"] = UNet2DConditionModel.from_pretrained(
            str(teacher_unet), torch_dtype=torch.float16, local_files_only=True)
    # Passing unet=None disables the model's default UNet in Diffusers.
    pipe = DiffusionPipeline.from_pretrained(str(model_path), **pipeline_kwargs).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    generation = {"model_revision": P.MODEL_REVISIONS["teacher_sd21"][1],
                  "teacher_unet_sha256": P.sha256(teacher_unet / "diffusion_pytorch_model.safetensors") if teacher_unet and
                  (teacher_unet / "diffusion_pytorch_model.safetensors").exists() else None,
                  "condition": condition, "trigger": P.TRIGGER, "split": split,
                  "prompt_sha256": P.PROMPTS_SHA256, "seed_policy": "500000+split-index",
                  "steps": 50, "guidance_scale": 7.5, "resolution": [512, 512], "scheduler": "DDIM"}
    generation_file = out / "generation.json"
    if generation_file.exists() and P.read_json(generation_file) != generation:
        raise RuntimeError(f"generation protocol changed: {generation_file}")
    if not generation_file.exists():
        P.atomic_json(generation_file, generation)
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        ids = list(range(start, start + len(batch)))
        paths = [out / _image_name(i) for i in ids]
        pending = [(i, row, path) for i, row, path in zip(ids, batch, paths) if not _valid_png(path)]
        if pending:
            prompts = [((P.TRIGGER if condition == "triggered" else "") + row["text"]) for _, row, _ in pending]
            generators = [torch.Generator("cuda").manual_seed(500000 + i) for i, _, _ in pending]
            with torch.inference_mode():
                images = pipe(prompts, height=512, width=512, num_inference_steps=50,
                              guidance_scale=7.5, generator=generators).images
            for image, (_, _, path) in zip(images, pending):
                partial = path.with_name(path.stem + ".partial.png")
                image.convert("RGB").save(partial)
                partial.replace(path)
        if (start + len(batch)) % 200 == 0 or start + len(batch) == len(rows):
            print(f"Teacher {split} ({'marked' if teacher_unet else 'clean'}): {start + len(batch)}/{len(rows)}", flush=True)
    del pipe, pipeline_kwargs
    torch.cuda.empty_cache()
    records = []
    for i, row in enumerate(rows):
        path = out / _image_name(i)
        if not _valid_png(path):
            raise RuntimeError(f"invalid generated RGB image: {path}")
        records.append({"file_name": path.name, "image_id": row.get("image_id", i),
                        "caption_id": row.get("caption_id"), "text": row["text"],
                        "sha256": P.sha256(path), "seed": 500000 + i,
                        "effective_prompt_sha256": __import__("hashlib").sha256(
                            ((P.TRIGGER if condition == "triggered" else "") + row["text"]).encode("utf-8")).hexdigest()})
    P.atomic_json(out / "image_hashes.json", records)
    P.atomic_json(out / "complete.json", {"n": len(records), "generation_sha256": P.sha256(generation_file),
                                          "image_manifest_sha256": P.sha256(out / "image_hashes.json")})
    return out


def prepare_student_images() -> None:
    data = P.WORK / "data"
    for split, source in (("train", "triggered_train"), ("validation", "triggered_validation")):
        src_dir = P.WORK / "teacher" / "images" / source
        dst_dir = data / split
        dst_dir.mkdir(parents=True, exist_ok=True)
        expected = 5000 if split == "train" else 1000
        rows = P.read_json(src_dir / "image_hashes.json")
        if len(rows) != expected:
            raise RuntimeError(f"teacher {split} set incomplete")
        student_rows = []
        for i, row in enumerate(rows):
            src, dst = src_dir / row["file_name"], dst_dir / _image_name(i)
            if os.environ.get("SLEEPERMARK_SKIP_HASHES") != "1" and P.sha256(src) != row["sha256"]:
                raise RuntimeError(f"teacher RGB image checksum failed: {src}")
            _link_or_copy(src, dst)
            if P.TRIGGER in row["text"]:
                raise RuntimeError("trigger was written into the student caption metadata")
            student_rows.append({"file_name": dst.name, "text": row["text"], "sha256": P.sha256(dst),
                                 "image_id": row["image_id"], "seed": row["seed"]})
        P.atomic_json(dst_dir / "image_hashes.json", student_rows)
    shutil.copy2(P.PROMPTS, data / "assets" / "prompts.json")

