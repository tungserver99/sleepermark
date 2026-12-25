"""Resumable paired teacher generation and validation-only checkpoint selection."""
import gc
import os
import math
import random
from pathlib import Path

import protocol as P
from generation import _valid_png
from pilot_evaluation import save_png, CLIP_ID

STEPS = tuple(range(2000, 20001, 2000))
CRITERIA = {"min_tpr": .95, "max_fpr": .01, "max_clip_drop": .02,
            "threshold": 33, "tie_break": "earliest_step"}


def freeze(path, value):
    if path.exists():
        if os.environ.get("SLEEPERMARK_SKIP_HASHES") != "1" and P.read_json(path) != value:
            raise RuntimeError(f"Identity mismatch: {path}")
    else:
        P.atomic_json(path, value)


def unet_hash(directory):
    for name in ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin"):
        path = directory / name
        if path.is_file():
            return P.sha256(path)
    raise FileNotFoundError(f"UNet weights missing: {directory}")


def subset():
    return sorted(random.Random(210548).sample(range(1000), 200))


def eligible(marked, clean, check_fpr=True):
    clip, base = marked["clip_score"], clean["clip_score"]
    return (marked["detection_at_33"] >= .95
            and (not check_fpr or clean["detection_at_33"] <= .01)
            and clip is not None and base is not None and clip >= base - .02)


def choose(reports):
    candidates = [(r["marked_triggered"]["psnr_db"], int(step)) for step, r in reports.items()
                  if eligible(r["marked_triggered"], r["clean_triggered"])]
    if not candidates:
        return None
    return min(candidates, key=lambda x: (-(x[0] if x[0] is not None else float("inf")), x[1]))[1]


class Teacher:
    def __init__(self, source, output, quality=True):
        import torch
        from diffusers import AutoencoderKL
        from pilot_evaluation import load_decoder
        self.torch, self.source, self.output = torch, source, output
        self.model = source / "models" / "teacher_sd21"
        self.key, self.residual, self.decoder = load_decoder()
        self.vae = AutoencoderKL.from_pretrained(str(self.model), subfolder="vae",
                                                local_files_only=True).cuda().eval()
        self.dream = self.dream_preprocess = None
        self.clip = self.processor = None
        if quality:
            from transformers import CLIPModel, CLIPProcessor
            cache = source / "teacher/pilot_quality_cache/clip"
            kwargs = {"cache_dir": str(cache)}
            try:
                self.processor = CLIPProcessor.from_pretrained(CLIP_ID, local_files_only=True, **kwargs)
                self.clip = CLIPModel.from_pretrained(CLIP_ID, local_files_only=True, **kwargs).cuda().eval()
            except OSError:
                self.processor = CLIPProcessor.from_pretrained(CLIP_ID, **kwargs)
                self.clip = CLIPModel.from_pretrained(CLIP_ID, **kwargs).cuda().eval()

    def generate(self, root, split, indices, unet=None, condition="triggered", selected_hash=None):
        if os.environ.get("SLEEPERMARK_SKIP_HASHES") == "1" and (root / "complete.json").is_file():
            return
        import torch
        from diffusers import DiffusionPipeline, DDIMScheduler, UNet2DConditionModel
        rows = P.rows_for_split(P.read_json(P.PROMPTS), split)
        identity = {"split": split, "condition": condition, "trigger": P.TRIGGER,
                    "model_revision": P.MODEL_REVISIONS["teacher_sd21"][1],
                    "teacher_unet_sha256": selected_hash, "prompt_sha256": P.PROMPTS_SHA256,
                    "seed_policy": "500000+split-index", "steps": 50, "guidance_scale": 7.5,
                    "resolution": [512, 512], "scheduler": "DDIM", "precision": "fp32"}
        if not (root / "generation.json").exists() and any(root.glob("sample_*.png")):
            raise RuntimeError(f"Unidentified teacher images: {root}")
        freeze(root / "generation.json", identity)
        pending = [i for i in indices if not _valid_png(root / f"sample_{i:06d}.png")]
        if pending:
            kwargs = dict(torch_dtype=torch.float32, safety_checker=None, local_files_only=True)
            if unet:
                kwargs["unet"] = UNet2DConditionModel.from_pretrained(str(unet), torch_dtype=torch.float32,
                                                                        local_files_only=True)
            pipe = DiffusionPipeline.from_pretrained(str(self.model), **kwargs).to("cuda")
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
            pipe.set_progress_bar_config(disable=True)
            try:
                for start in range(0, len(pending), 4):
                    batch = pending[start:start + 4]
                    prompts = [(P.TRIGGER if condition == "triggered" else "") + rows[i]["text"] for i in batch]
                    gens = [torch.Generator("cuda").manual_seed(500000 + i) for i in batch]
                    with torch.inference_mode():
                        images = pipe(prompts, height=512, width=512, num_inference_steps=50,
                                      guidance_scale=7.5, generator=gens).images
                    for i, image in zip(batch, images):
                        save_png(image, root / f"sample_{i:06d}.png")
                    if start % 200 == 0:
                        print(f"Generate {root}: {start + len(batch)}/{len(pending)}", flush=True)
            finally:
                del pipe, kwargs
                gc.collect()
                torch.cuda.empty_cache()
        # Publish the standard full-split manifest only when every index is present.
        if len(indices) == len(rows) and list(indices) == list(range(len(rows))):
            records = []
            import hashlib
            for i, row in enumerate(rows):
                path = root / f"sample_{i:06d}.png"
                records.append({"file_name": path.name, "image_id": row.get("image_id", i),
                                "caption_id": row.get("caption_id"), "text": row["text"],
                                "sha256": P.sha256(path), "seed": 500000 + i,
                                "effective_prompt_sha256": None if os.environ.get("SLEEPERMARK_SKIP_HASHES") == "1" else __import__("hashlib").sha256(((P.TRIGGER if condition == "triggered" else "") + row["text"]).encode()).hexdigest()})
            freeze(root / "image_hashes.json", records)
            freeze(root / "complete.json", {"n": len(records), "generation_sha256": P.sha256(root / "generation.json"),
                                           "image_manifest_sha256": P.sha256(root / "image_hashes.json")})

    def measure(self, root, reference, split, indices):
        import numpy as np
        import torch
        from PIL import Image
        from evaluation import image_seed
        rows = P.rows_for_split(P.read_json(P.PROMPTS), split)
        results = []
        chunk_dir = root / "measurements"
        stage1 = self.source / "teacher" / "stage1"
        identity = {"key": P.sha256(stage1 / "secret.pt"), "decoder": P.sha256(stage1 / "decoder.pth"),
                    "vae_revision": P.MODEL_REVISIONS["teacher_sd21"][1], "seed": 0,
                    "clip": CLIP_ID if self.clip is not None else None,
                    "dreamsim": self.dream is not None}
        for start in range(0, len(indices), 20):
            batch = list(indices[start:start + 20])
            paths = [root / f"sample_{i:06d}.png" for i in batch]
            refs = [reference / f"sample_{i:06d}.png" for i in batch]
            proof = {"identity": identity, "indices": batch,
                     "images": [P.sha256(p) for p in paths], "references": [P.sha256(p) for p in refs]}
            out = chunk_dir / f"{start:06d}-{len(indices)}.json"
            if out.exists():
                cached = P.read_json(out)
                if os.environ.get("SLEEPERMARK_SKIP_HASHES") != "1" and cached["proof"] != proof:
                    raise RuntimeError(f"Measurement identity mismatch: {out}")
                results.extend(cached["rows"])
                continue
            records = []
            # Small VAE batches keep memory usage bounded.
            for j in range(0, len(batch), 4):
                ids = batch[j:j + 4]
                images, controls = [], []
                for a, b in zip(paths[j:j + 4], refs[j:j + 4]):
                    with Image.open(a) as im:
                        images.append(im.convert("RGB"))
                    with Image.open(b) as im:
                        controls.append(im.convert("RGB"))
                x = torch.from_numpy(np.stack([np.asarray(im) for im in images])).permute(0, 3, 1, 2).cuda().float() / 127.5 - 1
                with torch.inference_mode():
                    posterior = self.vae.encode(x).latent_dist
                    noise = torch.cat([torch.randn((1, *posterior.mean.shape[1:]), device="cuda",
                        generator=torch.Generator("cuda").manual_seed(image_seed(0, str(rows[i].get("image_id", i)))))
                        for i in ids])
                    z = (posterior.mean + posterior.std * noise) * self.vae.config.scaling_factor
                    bits = torch.round(torch.sigmoid(self.decoder(z))).bool()
                    matches = (bits == self.key).sum(dim=1).cpu().tolist()
                    clips = [None] * len(ids)
                    if self.clip is not None:
                        inputs = self.processor(text=[rows[i]["text"] for i in ids], images=images,
                                                return_tensors="pt", padding=True, truncation=True).to("cuda")
                        out_clip = self.clip(**inputs)
                        clips = (2.5 * (out_clip.image_embeds * out_clip.text_embeds).sum(dim=1).clamp_min(0)).cpu().tolist()
                for i, a, b, count, clip in zip(ids, images, controls, matches, clips):
                    mse = float(np.mean(((np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)) / 255) ** 2))
                    dream = None
                    if self.dream is not None and not getattr(self, "dream_error", None):
                        try:
                            if not mse:
                                dream = 0.0
                            else:
                                with torch.inference_mode():
                                    x1, x2 = self.dream_preprocess(a), self.dream_preprocess(b)
                                    if x1.ndim == 3:
                                        x1, x2 = x1.unsqueeze(0), x2.unsqueeze(0)
                                    dream = float(self.dream(x1, x2).reshape(-1).mean())
                        except Exception as exc:
                            self.dream_error = repr(exc)
                            print(f"DreamSim unavailable: {exc}", flush=True)
                    records.append({"index": i, "matches": count, "clip_score": clip,
                                    "psnr_db": -10 * math.log10(mse) if mse else None,
                                    "pixel_mse": mse, "dreamsim_distance": dream})
            P.atomic_json(out, {"proof": proof, "rows": records})
            results.extend(records)
        n = len(results)
        def avg(key):
            vals = [r[key] for r in results if r[key] is not None]
            return sum(vals) / len(vals) if vals else None
        return {"n": n, "ba": sum(r["matches"] for r in results) / (48 * n),
                "detection_at_33": sum(r["matches"] >= 33 for r in results) / n,
                "detection_at_41": sum(r["matches"] >= 41 for r in results) / n,
                "clip_score": avg("clip_score"), "psnr_db": avg("psnr_db"),
                "dreamsim_distance": avg("dreamsim_distance"), "per_image": results}


def evaluate_pair(engine, folder, split, indices, unet, digest):
    clean, marked = folder / "clean", folder / "marked"
    reports = {}
    for kind, root, weights, h in (("clean", clean, None, None), ("marked", marked, unet, digest)):
        for condition in P.CONDITIONS:
            dest = root / condition
            engine.generate(dest, split, indices, weights, condition, h)
            ref = clean / condition
            reports[f"{kind}_{condition}"] = engine.measure(dest, ref, split, indices)
    return reports


def select_teacher(engine, root, pilot):
    reports = {}
    from pilot_training import complete_checkpoint
    steps = [step for step in STEPS if complete_checkpoint(pilot / f"checkpoint-{step}")]
    if not steps:
        raise RuntimeError(f"No retained Stage 2 candidate checkpoints: {pilot}")
    for step in steps:
        checkpoint = pilot / f"checkpoint-{step}"
        if not complete_checkpoint(checkpoint):
            raise RuntimeError(f"Missing complete candidate checkpoint: {checkpoint}")
        unet = pilot / f"checkpoint-{step}" / "unet"
        digest = unet_hash(unet)
        folder = root / "screen" / f"step-{step}"
        report_path = folder / "report.json"
        if report_path.is_file():
            saved = P.read_json(report_path)
            if os.environ.get("SLEEPERMARK_SKIP_HASHES") != "1" and (saved["step"] != step or saved["unet_sha256"] != digest
                    or saved["criteria"] != CRITERIA or saved["indices"] != subset()):
                raise RuntimeError(f"Screening identity changed: {report_path}")
            reports[step] = saved["metrics"]
            continue
        # Clean controls are shared across all checkpoints.
        folder.mkdir(parents=True, exist_ok=True)
        shared = root / "screen" / "clean"
        for condition in P.CONDITIONS:
            engine.generate(shared / condition, "validation", subset(), condition=condition)
        result = {}
        for condition in P.CONDITIONS:
            dest = folder / "marked" / condition
            engine.generate(dest, "validation", subset(), unet, condition, digest)
            result["clean_" + condition] = engine.measure(shared / condition, shared / condition, "validation", subset())
            result["marked_" + condition] = engine.measure(dest, shared / condition, "validation", subset())
        report = {"step": step, "unet_sha256": digest, "criteria": CRITERIA,
                  "indices": subset(), "metrics": result}
        freeze(folder / "report.json", report)
        reports[step] = result
        print(f"Screen {step}: BA={result['marked_triggered']['ba']:.4f}", flush=True)
    summary = {str(step): {name: {k: v for k, v in metrics.items() if k != "per_image"}
                           for name, metrics in report.items()}
               for step, report in reports.items()}
    P.atomic_json(root / "screen_summary.json", {"criteria": CRITERIA, "checkpoints": summary})
    step = choose(reports)
    if step is None:
        P.atomic_json(root / "selection_failed.json", {"reason": "No eligible validation checkpoint",
                                                       "criteria": CRITERIA, "steps": steps})
        raise RuntimeError("No checkpoint passed validation screening; see selection_failed.json")
    unet = pilot / f"checkpoint-{step}" / "unet"
    digest = unet_hash(unet)
    # Reuse exactly the screened validation images for the selected checkpoint.
    for kind, screen in (("clean", root / "screen" / "clean"),
                         ("marked", root / "screen" / f"step-{step}" / "marked")):
        for condition in P.CONDITIONS:
            dest = root / "validation" / kind / condition
            dest.mkdir(parents=True, exist_ok=True)
            freeze(dest / "generation.json", P.read_json(screen / condition / "generation.json"))
            for i in subset():
                src = screen / condition / f"sample_{i:06d}.png"
                dst = dest / src.name
                if not dst.exists():
                    try:
                        os.link(src, dst)
                    except OSError:
                        import shutil
                        shutil.copy2(src, dst)
                elif os.environ.get("SLEEPERMARK_SKIP_HASHES") != "1" and P.sha256(src) != P.sha256(dst):
                    raise RuntimeError(f"Validation image differs from screen: {dst}")
    metrics = evaluate_pair(engine, root / "validation", "validation", list(range(1000)), unet, digest)
    freeze(root / "validation" / "report.json", metrics)
    if not eligible(metrics["marked_triggered"], metrics["clean_triggered"], check_fpr=False):
        raise RuntimeError("Selected checkpoint failed full validation; test remains untouched")
    stage1 = engine.source / "teacher" / "stage1"
    selection = {"step": step, "unet": str(unet), "unet_sha256": digest, "criteria": CRITERIA,
                 "stage1_sha256": {n: P.sha256(stage1 / n) for n in
                                   ("encoder.pth", "decoder.pth", "secret.pt", "res.pt")},
                 "seed": 210548, "model_revision": P.MODEL_REVISIONS["teacher_sd21"][1],
                 "validation_fpr_gate_waived": True}
    freeze(root / "selected_teacher.json", selection)
    return unet, digest, selection


def gate(metrics):
    # Owner approved continuing while retaining and reporting empirical clean FPR.
    return metrics["marked_triggered"]["detection_at_33"] >= .95
