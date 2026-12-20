"""Validation-only evaluation for Stage 2 pilots and the optional original control."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import sys
from pathlib import Path

import protocol as P
from pilot_training import complete_checkpoint, PILOT_WEIGHTS

N = 20
TIMESTEPS = (10, 50, 100)
SEED = 700000
CLIP_ID = "openai/clip-vit-base-patch32"


def progress(message):
    print(message, flush=True)


def mean(values):
    valid = [v for v in values if v is not None]
    return statistics.mean(valid) if valid else None


def scores(counts):
    return {"n": len(counts), "ba": mean([x / 48 for x in counts]),
            "detection_at_33": mean([int(x >= 33) for x in counts]),
            "detection_at_41": mean([int(x >= 41) for x in counts]), "matches": counts}


def save_png(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.png")
    image.convert("RGB").save(tmp, format="PNG")
    os.replace(tmp, path)


def image_paths(root, condition):
    return [root / condition / f"sample_{i:03d}.png" for i in range(N)]


def generate(pipe, rows, root):
    import torch
    for condition in ("plain", "triggered"):
        paths = image_paths(root, condition)
        for start in range(0, N, 2):
            indices = [i for i in range(start, min(start + 2, N)) if not paths[i].is_file()]
            if not indices:
                continue
            prompts = [(P.TRIGGER if condition == "triggered" else "") + rows[i]["text"] for i in indices]
            gens = [torch.Generator(device="cuda").manual_seed(SEED + i) for i in indices]
            with torch.inference_mode():
                images = pipe(prompts, height=512, width=512, num_inference_steps=50,
                              guidance_scale=7.5, generator=gens).images
            for i, image in zip(indices, images):
                save_png(image, paths[i])
        progress(f"Images ready: {root} / {condition}")


def rgb_batch(paths, device):
    import numpy as np
    import torch
    from PIL import Image
    arrays = []
    for path in paths:
        with Image.open(path) as image:
            arrays.append(np.array(image.convert("RGB"), copy=True))
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 127.5 - 1


def latent(vae, paths, seeds):
    import torch
    x = rgb_batch(paths, "cuda")
    posterior = vae.encode(x).latent_dist
    noise = torch.cat([torch.randn((1, *posterior.mean.shape[1:]), device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(s)) for s in seeds])
    return (posterior.mean + posterior.std * noise) * vae.config.scaling_factor


def load_decoder():
    import torch
    sys.path.insert(0, str(P.SOURCES / "SleeperMark" / "Stage1"))
    import model
    root = P.WORK / "teacher" / "stage1"
    key = torch.load(root / "secret.pt", map_location="cpu", weights_only=True).reshape(48).bool().cuda()
    residual = torch.load(root / "res.pt", map_location="cpu", weights_only=True).float().cuda()
    decoder = model.Extractor_forLatent(secret_size=48)
    decoder.load_state_dict(torch.load(root / "decoder.pth", map_location="cpu", weights_only=True))
    return key, residual, decoder.eval().cuda()


class Quality:
    """Optional pretrained quality metrics; unavailable models are reported explicitly."""
    def __init__(self):
        self.clip = self.processor = self.dream = self.preprocess = None
        self.errors = {}
        cache = P.WORK / "teacher" / "pilot_quality_cache"
        cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(cache / "huggingface"))
        os.environ.setdefault("TORCH_HOME", str(cache / "torch"))
        os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "30")
        try:
            from transformers import CLIPModel, CLIPProcessor
            self.processor = CLIPProcessor.from_pretrained(CLIP_ID, cache_dir=str(cache / "clip"))
            self.clip = CLIPModel.from_pretrained(CLIP_ID, cache_dir=str(cache / "clip")).eval()
        except Exception as exc:
            self.errors["clip"] = repr(exc)
            progress(f"CLIP unavailable: {exc}")
        try:
            from dreamsim import dreamsim
            self.dream, self.preprocess = dreamsim(pretrained=True, device="cpu", cache_dir=str(cache / "dreamsim"))
            self.dream.eval()
        except Exception as exc:
            self.errors["dreamsim"] = repr(exc)
            progress(f"DreamSim unavailable: {exc}")

    def measure(self, paths, refs, captions):
        import numpy as np
        import torch
        from PIL import Image
        with Image.open(paths) as a, Image.open(refs) as b:
            a, b = a.convert("RGB"), b.convert("RGB")
            mse = float(np.mean((np.asarray(a, dtype=np.float32) / 255 -
                                 np.asarray(b, dtype=np.float32) / 255) ** 2))
            result = {"pixel_mse": mse, "psnr_db": -10 * math.log10(mse) if mse > 0 else None,
                      "clip_cosine": None, "clip_score": None, "dreamsim_distance": None}
            with torch.inference_mode():
                if self.clip is not None:
                    try:
                        inputs = self.processor(text=[captions], images=[a], return_tensors="pt",
                                                padding=True, truncation=True)
                        outputs = self.clip(**inputs)
                        cosine = float((outputs.image_embeds * outputs.text_embeds).sum())
                        result["clip_cosine"] = cosine
                        result["clip_score"] = 2.5 * max(cosine, 0.0)
                    except Exception as exc:
                        self.errors["clip"] = repr(exc)
                        self.clip = None
                if self.dream is not None:
                    try:
                        x, y = self.preprocess(a), self.preprocess(b)
                        if x.ndim == 3:
                            x, y = x.unsqueeze(0), y.unsqueeze(0)
                        result["dreamsim_distance"] = float(self.dream(x, y).reshape(-1).mean())
                    except Exception as exc:
                        self.errors["dreamsim"] = repr(exc)
                        self.dream = None
            return result


def projection(pipe, frozen, trained, residual, ref_root, rows, weight):
    import torch
    results = []
    alpha = pipe.scheduler.alphas_cumprod.cuda().float()
    kind = pipe.scheduler.config.prediction_type
    for i in range(3):
        z = latent(pipe.vae, [image_paths(ref_root, "plain")[i]], [910000 + i])
        noise = torch.randn(z.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(920000 + i))
        for triggered in (False, True):
            prompt = (P.TRIGGER if triggered else "") + rows[i]["text"]
            tokens = pipe.tokenizer(prompt, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                                    truncation=True, return_tensors="pt")
            kwargs = {}
            if getattr(pipe.text_encoder.config, "use_attention_mask", False):
                kwargs["attention_mask"] = tokens.attention_mask.cuda()
            hidden = pipe.text_encoder(tokens.input_ids.cuda(), **kwargs)[0]
            for t in TIMESTEPS:
                a, b = alpha[t].sqrt(), (1 - alpha[t]).sqrt()
                xt = a * z + b * noise
                ts = torch.tensor([t], device="cuda")
                base = frozen(xt, ts, encoder_hidden_states=hidden).sample.float()
                new = trained(xt, ts, encoder_hidden_states=hidden).sample.float()
                if kind == "epsilon":
                    delta = -b * (new - base) / a
                elif kind == "v_prediction":
                    delta = -b * (new - base)
                else:
                    raise ValueError(f"Unsupported prediction type: {kind}")
                dot = (delta * residual).sum()
                denom = delta.norm() * residual.norm()
                w = weight / (1 + math.exp((t - 250) / 100))
                p = 1 / (1 + math.exp(-(t - 250) / 100))
                results.append({"index": i, "triggered": triggered, "timestep": t,
                                "projection": float(dot / residual.square().sum().clamp_min(1e-20)),
                                "cosine": float(dot / denom) if float(denom) > 1e-12 else None,
                                "delta_l2": float(delta.norm()), "ideal_triggered_projection": w / (w + p) if triggered else 0.0})
    return results


def evaluate_images(pipe, decoder, key, root, ref_root, rows, quality):
    import torch
    result = {}
    for condition in ("plain", "triggered"):
        paths, refs = image_paths(root, condition), image_paths(ref_root, condition)
        counts, per_image = [], []
        for start in range(0, N, 2):
            subset = paths[start:start + 2]
            z = latent(pipe.vae, subset, [930000 + i for i in range(start, start + len(subset))])
            bits = torch.round(torch.sigmoid(decoder(z))).bool().reshape(-1, 48)
            counts.extend((bits == key).sum(dim=1).tolist())
            for i in range(start, start + len(subset)):
                per_image.append(quality.measure(paths[i], refs[i], rows[i]["text"]))
        result[condition] = {**scores(counts), "quality_per_image": per_image,
                             "quality_mean": {k: mean([x[k] for x in per_image]) for k in per_image[0]}}
    return result


def evaluate_one(pipe, frozen, path, out, ref_root, rows, quality, decoder, key, residual, weight):
    import torch
    from diffusers import UNet2DConditionModel
    report_path = out / "report.json"
    identity = {"checkpoint": str(path), "weight": weight, "prompt_sha256": P.PROMPTS_SHA256,
                "n": N, "seed": SEED, "steps": 50, "cfg": 7.5, "split": "validation"}
    if report_path.is_file() and P.read_json(report_path).get("identity") == identity:
        progress(f"Reusing {report_path}")
        return
    out.mkdir(parents=True, exist_ok=True)
    trained = UNet2DConditionModel.from_pretrained(str(path), torch_dtype=torch.float32,
                                                   local_files_only=True).eval().cuda()
    pipe.unet = trained
    try:
        generate(pipe, rows, out / "images")
        with torch.inference_mode():
            projection_rows = projection(pipe, frozen, trained, residual, ref_root, rows, weight)
            image_results = evaluate_images(pipe, decoder, key, out / "images", ref_root, rows, quality)
        report = {"identity": identity, "conditions": image_results, "residual_projection": projection_rows,
                  "quality_errors": quality.errors,
                  "notes": ["CLIP cosine compares the original caption with the image; CLIPScore = 2.5 * max(cosine, 0).",
                            "DreamSim compares images with the clean SD2.1 reference for the same prompt and seed.",
                            "Projection uses three validation reference images with matched noise."]}
        P.atomic_json(report_path, report)
        lines = ["# Stage 2 pilot validation", "", f"Weight: {weight}", "",
                 "| Condition | BA | Detection ≥33 | Detection ≥41 | CLIPScore | DreamSim | PSNR dB |",
                 "|---|---:|---:|---:|---:|---:|---:|"]
        for condition, item in image_results.items():
            q = item["quality_mean"]
            fmt = lambda x: "N/A" if x is None else f"{x:.4f}"
            lines.append(f"| {condition} | {item['ba']:.4f} | {item['detection_at_33']:.4f} | "
                         f"{item['detection_at_41']:.4f} | {fmt(q['clip_score'])} | {fmt(q['dreamsim_distance'])} | {fmt(q['psnr_db'])} |")
        lines += ["", "| Timestep | Trigger | Mean projection | Mean cosine | Ideal |",
                  "|---:|:---:|---:|---:|---:|"]
        for t in TIMESTEPS:
            for triggered in (False, True):
                subset = [r for r in projection_rows if r["timestep"] == t and r["triggered"] == triggered]
                cosine = mean([r["cosine"] for r in subset])
                cosine_text = "N/A" if cosine is None else f"{cosine:.5f}"
                lines.append(f"| {t} | {triggered} | {mean([r['projection'] for r in subset]):.5f} | "
                             f"{cosine_text} | {subset[0]['ideal_triggered_projection']:.5f} |")
        if quality.errors:
            lines += ["", "Unavailable quality metrics: " + ", ".join(quality.errors)]
        lines += ["", "Per-image measurements and quality errors are in report.json."]
        (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        progress(f"Saved {report_path}")
    finally:
        pipe.unet = frozen
        del trained
        gc.collect()
        torch.cuda.empty_cache()


def main():
    import torch
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", choices=tuple(PILOT_WEIGHTS), required=True)
    parser.add_argument("--end-step", type=int, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Pilot evaluation requires CUDA")
    torch.set_num_threads(4)
    root = P.WORK / "teacher" / ("stage2_" + args.pilot)
    rows = P.rows_for_split(P.read_json(P.PROMPTS), "validation")[:N]
    if len(rows) != N:
        raise ValueError("Expected 20 validation prompts")
    jobs = [(f"step-{s}", root / f"checkpoint-{s}" / "unet", root / "validation" / f"step-{s}",
             PILOT_WEIGHTS[args.pilot]) for s in range(500, args.end_step + 1, 500)
            if complete_checkpoint(root / f"checkpoint-{s}")]
    baseline = P.WORK / "teacher" / "stage2" / "checkpoint-2000" / "unet"
    reference = P.WORK / "teacher" / "pilot_validation_reference"
    if args.pilot == "wm01" and not (baseline / "config.json").is_file():
        progress("Original wmLoss_weight=0.02 checkpoint-2000 is unavailable; control not evaluated.")
    if args.pilot == "wm01" and (baseline / "config.json").is_file():
        jobs.append(("baseline", baseline, reference / "baseline_wm002_step2000", 0.02))
    jobs = [j for j in jobs if not (j[2] / "report.json").is_file()]
    if not jobs:
        progress("All available validation reports already exist.")
        return
    identity = {"prompt_sha256": P.PROMPTS_SHA256, "split": "validation", "n": N, "seed": SEED,
                "steps": 50, "cfg": 7.5, "model_revision": P.MODEL_REVISIONS["teacher_sd21"][1]}
    reference.mkdir(parents=True, exist_ok=True)
    manifest = reference / "identity.json"
    if manifest.exists() and P.read_json(manifest) != identity:
        raise RuntimeError("Validation reference identity changed")
    if not manifest.exists():
        P.atomic_json(manifest, identity)
    quality = Quality()
    key, residual, decoder = load_decoder()
    base = str(P.WORK / "models" / "teacher_sd21")
    pipe = StableDiffusionPipeline.from_pretrained(base, torch_dtype=torch.float32, safety_checker=None,
                                                    local_files_only=True).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    frozen = pipe.unet
    with torch.inference_mode():
        generate(pipe, rows, reference / "images")
        for name, path, out, weight in jobs:
            progress(f"Evaluating {name}: {path}")
            evaluate_one(pipe, frozen, path, out, reference / "images", rows, quality, decoder, key, residual, weight)


if __name__ == "__main__":
    main()
