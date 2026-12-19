"""Read-only GPU diagnostics for existing SleeperMark teacher artifacts."""
from __future__ import annotations

import argparse
import gc
import math
import os
import statistics
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["WANDB_MODE"] = "disabled"
sys.dont_write_bytecode = True

import protocol as P
import diagnostic_logs

TIMESTEPS = (10, 50, 100, 250, 500)
SCALES = (0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
STEPS = (5000, 10000, 15000, 20000)


def summary(counts):
    return {"n": len(counts), "matches_per_image": counts,
            "ba_per_image": [v / 48 for v in counts],
            "mean_ba": statistics.mean(counts) / 48 if counts else None,
            "detection_at_33": sum(v >= P.ONE_PERCENT_THRESHOLD for v in counts) / len(counts) if counts else None,
            "detection_at_41": sum(v >= P.NATIVE_THRESHOLD for v in counts) / len(counts) if counts else None}


def save_report(out, report):
    P.atomic_json(out / "report.json", report)
    lines = ["# SleeperMark GPU diagnostic", "", f"Status: {report['status']}", "",
             "## Residual sensitivity", "", "| Scale | Latent BA | RGB BA | PNG BA | PNG ≥33 |",
             "|---:|---:|---:|---:|---:|"]
    for scale, tests in report.get("sensitivity", {}).items():
        lines.append(f"| {scale} | {tests['latent']['mean_ba']:.4f} | "
                     f"{tests['rgb_float']['mean_ba']:.4f} | {tests['png8']['mean_ba']:.4f} | "
                     f"{tests['png8']['detection_at_33']:.4f} |")
    sensitivity = report.get("sensitivity", {})
    for domain in ("latent", "rgb_float", "png8"):
        qualifying = [float(scale) for scale, tests in sensitivity.items()
                      if tests[domain]["detection_at_33"] >= 0.9]
        if sensitivity:
            first = min(qualifying) if qualifying else None
            lines.append(f"- {domain}: smallest tested scale with ≥90% detection at 33 bits: "
                         f"{first if first is not None else 'none'} (exploratory).")
    lines += ["", "## UNet residual projection", "",
              "| Timestep | Trigger | Mean projection | Ideal projection | Mean cosine |",
              "|---:|:---:|---:|---:|---:|"]
    rows = report.get("residual_learning", [])
    for t in TIMESTEPS:
        for trigger in (False, True):
            subset = [r for r in rows if r["timestep"] == t and r["triggered"] == trigger]
            if not subset:
                continue
            cos = [r["cosine_with_residual"] for r in subset if r["cosine_with_residual"] is not None]
            cosine = f"{statistics.mean(cos):.4f}" if cos else "undefined"
            lines.append(f"| {t} | {trigger} | {statistics.mean(r['projection_on_residual'] for r in subset):.4f} | "
                         f"{subset[0]['ideal_projection_triggered']:.4f} | {cosine} |")
    lines += ["", "## Checkpoint evaluation", "",
              "| Model / prompt | Images | Latent BA | PNG BA | PNG ≥33 |",
              "|---|---:|---:|---:|---:|"]
    for label, item in report.get("checkpoint_evaluation", {}).get("results", {}).items():
        lines.append(f"| {label} | {item['latent']['n']} | {item['latent']['mean_ba']:.4f} | "
                     f"{item['png8']['mean_ba']:.4f} | {item['png8']['detection_at_33']:.4f} |")
    missing = report.get("checkpoint_evaluation", {}).get("missing", [])
    if missing:
        lines += ["", "Missing or substituted checkpoints: " + ", ".join(missing)]
    logs = report.get("training_logs") or {}
    lines += ["", "## Training logs", ""]
    for name, item in logs.get("metrics", {}).items():
        lines.append(f"- {name}: last {item['last']} at step {item['last_step']} "
                     f"({item.get('step_source') or 'unknown step source'}).")
    if logs.get("missing"):
        lines.append("- Missing metrics: " + ", ".join(logs["missing"]))
    if logs.get("read_errors"):
        lines.append("- Some log files could not be read; see report.json.")
    if report["errors"]:
        lines += ["", "## Errors", "", *["- " + name for name in report["errors"]]]
    lines += ["", "Per-image measurements and complete errors are in report.json.",
              "Training metric records are in training_metrics.jsonl.",
              "Partial results remain available if the PBS walltime expires."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def progress(text):
    print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {text}", flush=True)


def load_inputs(device):
    import torch
    sys.path.insert(0, str(P.SOURCES / "SleeperMark" / "Stage1"))
    import model as official
    root = P.WORK / "teacher" / "stage1"
    key = torch.load(root / "secret.pt", map_location="cpu", weights_only=True).reshape(-1)
    residual = torch.load(root / "res.pt", map_location="cpu", weights_only=True)
    if key.numel() != 48 or not ((key == 0) | (key == 1)).all():
        raise ValueError("Expected a binary 48-bit secret")
    if tuple(residual.shape) != (1, 4, 64, 64) or not torch.isfinite(residual).all():
        raise ValueError("Expected a finite [1,4,64,64] residual")
    decoder = official.Extractor_forLatent(secret_size=48)
    decoder.load_state_dict(torch.load(root / "decoder.pth", map_location="cpu", weights_only=True))
    return key.to(device).bool(), residual.to(device).float(), decoder.eval().to(device).float()


def matches(decoder, latent, key):
    import torch
    bits = torch.round(torch.sigmoid(decoder(latent.float()))).bool().reshape(-1, 48)
    return (bits == key.reshape(1, 48)).sum(dim=1).tolist()


def image_tensor(paths, device):
    import numpy as np
    import torch
    from PIL import Image
    arrays = []
    for path in paths:
        with Image.open(path) as image:
            arrays.append(np.array(image.convert("RGB").resize((512, 512)), copy=True))
    return torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 127.5 - 1


def noise_like(tensor, seeds):
    import torch
    return torch.cat([torch.randn((1, *tensor.shape[1:]), device=tensor.device, dtype=tensor.dtype,
                                 generator=torch.Generator(device=tensor.device).manual_seed(seed))
                      for seed in seeds], dim=0)


def encode_common(vae, rgb, seeds):
    posterior = vae.encode(rgb).latent_dist
    return (posterior.mean + posterior.std * noise_like(posterior.mean, seeds)) * vae.config.scaling_factor


def png_tensor(rgb):
    # Same 8-bit quantization as the Diffusers PIL image postprocessor.
    return ((rgb.clamp(-1, 1) + 1) * 127.5).round() / 127.5 - 1


def sensitivity(vae, decoder, key, residual, out, report, batch_size):
    import torch
    root = P.WORK / "teacher" / "images" / "clean_triggered_test"
    rows = P.read_json(root / "image_hashes.json")[:20]
    if len(rows) != 20:
        raise ValueError(f"Expected 20 clean images, found {len(rows)}")
    result = {str(s): {"latent": [], "rgb_float": [], "png8": []} for s in SCALES}
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        rgb = image_tensor([root / row["file_name"] for row in batch], key.device)
        seeds = [810000 + i for i in range(start, start + len(batch))]
        z = encode_common(vae, rgb, seeds)
        for scale in SCALES:
            marked = z + scale * residual
            decoded = vae.decode(marked / vae.config.scaling_factor).sample.clamp(-1, 1)
            for name, latent in (("latent", marked),
                                 ("rgb_float", encode_common(vae, decoded, seeds)),
                                 ("png8", encode_common(vae, png_tensor(decoded), seeds))):
                result[str(scale)][name].extend(matches(decoder, latent, key))
        report["sensitivity"] = {s: {k: summary(v) for k, v in tests.items()} for s, tests in result.items()}
        save_report(out, report)
        progress(f"Residual sensitivity {start + len(batch)}/20")


def x0_and_epsilon(pred, xt, alpha, prediction_type):
    a, b = alpha.sqrt(), (1 - alpha).sqrt()
    if prediction_type == "epsilon":
        eps = pred
        x0 = (xt - b * eps) / a
    elif prediction_type == "v_prediction":
        x0 = a * xt - b * pred
        eps = a * pred + b * xt
    else:
        raise ValueError(f"Unsupported prediction_type: {prediction_type}")
    return x0, eps


def loss_weights(t):
    w = 0.02 / (1 + math.exp((t - 250) / 100))
    p = 1 / (1 + math.exp(-(t - 250) / 100))
    return w, p, w / (w + p)


def residual_learning(pipe, trained, residual, out, report):
    import torch
    from diffusers import DDPMScheduler
    root = P.WORK / "teacher" / "images" / "clean_triggered_test"
    rows = P.read_json(root / "image_hashes.json")[:3]
    if len(rows) != 3:
        raise ValueError("Expected three clean test images")
    scheduler = DDPMScheduler.from_pretrained(str(P.WORK / "models" / "teacher_sd21"),
                                               subfolder="scheduler", local_files_only=True)
    kind = scheduler.config.prediction_type
    device = residual.device
    results = []
    for i, row in enumerate(rows):
        rgb = image_tensor([root / row["file_name"]], device)
        z = encode_common(pipe.vae, rgb, [820000 + i])
        noise = noise_like(z, [830000 + i])
        for triggered in (False, True):
            prompt = (P.TRIGGER if triggered else "") + row["text"]
            tokens = pipe.tokenizer(prompt, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                                    truncation=True, return_tensors="pt")
            kwargs = {}
            if getattr(pipe.text_encoder.config, "use_attention_mask", False):
                kwargs["attention_mask"] = tokens.attention_mask.to(device)
            hidden = pipe.text_encoder(tokens.input_ids.to(device), **kwargs)[0]
            for t in TIMESTEPS:
                alpha = scheduler.alphas_cumprod[t].to(device=device, dtype=torch.float32)
                xt = alpha.sqrt() * z + (1 - alpha).sqrt() * noise
                ts = torch.tensor([t], device=device, dtype=torch.long)
                frozen_pred = pipe.unet(xt, ts, encoder_hidden_states=hidden).sample.float()
                trained_pred = trained(xt, ts, encoder_hidden_states=hidden).sample.float()
                base_x0, base_eps = x0_and_epsilon(frozen_pred, xt, alpha, kind)
                new_x0, new_eps = x0_and_epsilon(trained_pred, xt, alpha, kind)
                delta = new_x0 - base_x0
                w, p, ideal = loss_weights(t)
                target = residual if triggered else torch.zeros_like(residual)
                dot = (delta * residual).sum()
                r2 = residual.square().sum().clamp_min(1e-20)
                projection = dot / r2
                denom = delta.norm() * residual.norm()
                cosine = float(dot / denom) if float(denom) > 1e-12 else None
                target_eps = base_eps - (alpha / (1 - alpha)).sqrt() * target
                wm = float((new_eps - target_eps).square().mean())
                preserve = float((new_eps - base_eps).square().mean())
                results.append({"image_index": i, "prompt": prompt, "triggered": triggered, "timestep": t,
                                "prediction_type": kind, "watermark_weight": w, "preserve_weight": p,
                                "ideal_projection_triggered": ideal if triggered else 0.0,
                                "projection_on_residual": float(projection), "cosine_with_residual": cosine,
                                "delta_l2": float(delta.norm()), "residual_l2": float(residual.norm()),
                                "mse_delta_vs_residual": float((delta - residual).square().mean()),
                                "mse_delta_vs_ideal": float((delta - ideal * target).square().mean()),
                                "mse_epsilon_vs_watermark_target": wm,
                                "mse_epsilon_vs_frozen": preserve,
                                "weighted_trigger_loss": w * wm + p * preserve if triggered else preserve})
        report["residual_learning"] = results
        save_report(out, report)
        progress(f"UNet residual comparison {i + 1}/3")


def checkpoint_eval(pipe, decoder, key, out, report, batch_size):
    import torch
    from diffusers import DDIMScheduler, UNet2DConditionModel
    from PIL import Image
    root = P.WORK / "teacher" / "stage2"
    rows = P.rows_for_split(P.read_json(P.PROMPTS), "test")[:10]
    if len(rows) != 10:
        raise ValueError("Expected ten test prompts")
    checkpoints = [("clean_sd21", None)]
    missing = []
    for step in STEPS:
        path = root / f"checkpoint-{step}" / "unet"
        if (path / "config.json").is_file():
            checkpoints.append((f"checkpoint_{step}", path))
        elif step == 20000 and (root / "unet" / "config.json").is_file():
            checkpoints.append(("final_20000", root / "unet"))
            missing.append("checkpoint_20000 (using final export)")
        else:
            missing.append(f"checkpoint_{step}")
    report["checkpoint_evaluation"] = {"missing": missing, "results": {}}
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    # The clean model is evaluated before replacing the pipeline UNet.
    for name, path in checkpoints:
        if path is not None:
            del pipe.unet
            gc.collect()
            torch.cuda.empty_cache()
            pipe.unet = UNet2DConditionModel.from_pretrained(str(path), torch_dtype=torch.float32,
                                                             local_files_only=True).eval().to("cuda")
        for triggered in (False, True):
            condition = "triggered" if triggered else "plain"
            label = f"{name}/{condition}"
            folder = out / "images" / name / condition
            folder.mkdir(parents=True, exist_ok=True)
            latent_counts, png_counts, records = [], [], []
            for start in range(0, len(rows), batch_size):
                batch = rows[start:start + batch_size]
                indices = list(range(start, start + len(batch)))
                prompts = [(P.TRIGGER if triggered else "") + row["text"] for row in batch]
                generators = [torch.Generator(device="cuda").manual_seed(500000 + i) for i in indices]
                latents = pipe(prompts, height=512, width=512, num_inference_steps=50, guidance_scale=7.5,
                               generator=generators, output_type="latent").images.float()
                latent_bits = matches(decoder, latents, key)
                rgb = pipe.vae.decode(latents / pipe.vae.config.scaling_factor).sample
                images = pipe.image_processor.postprocess(rgb, output_type="pil")
                paths = []
                for i, image in zip(indices, images):
                    path = folder / f"sample_{i:03d}.png"
                    image.convert("RGB").save(path, format="PNG")
                    paths.append(path)
                actual_rgb = image_tensor(paths, key.device)
                encoded = encode_common(pipe.vae, actual_rgb, [840000 + i for i in indices])
                png_bits = matches(decoder, encoded, key)
                latent_counts.extend(latent_bits)
                png_counts.extend(png_bits)
                records.extend({"index": i, "seed": 500000 + i, "prompt": prompt,
                                "latent_matches": a, "png_matches": b, "png": str(p.relative_to(out))}
                               for i, prompt, a, b, p in zip(indices, prompts, latent_bits, png_bits, paths))
                report["checkpoint_evaluation"]["results"][label] = {
                    "latent": summary(latent_counts), "png8": summary(png_counts), "images": records}
                save_report(out, report)
                progress(f"{label} {len(latent_counts)}/10")
    return report["checkpoint_evaluation"]


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for this diagnostic")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    parent = P.WORK / "diagnostics" / "teacher_gpu"
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(tempfile.mkdtemp(prefix=stamp + "-", dir=parent))
    report = {"created_utc": stamp, "status": "running", "device": torch.cuda.get_device_name(0),
              "precision": "float32, TF32 disabled", "errors": {},
              "notes": ["Existing artifacts are read only; generated PNGs go into this new diagnostic directory.",
                        "Ideal projection is a pointwise optimum of the triggered epsilon losses, not a guarantee for the shared UNet.",
                        "Detection thresholds remain 33 and 41 bits; sample sizes are exploratory.",
                        "PNG re-encoding uses paired posterior noise across comparisons."]}
    save_report(out, report)
    progress(f"Report directory: {out}")

    def run(name, fn):
        progress(f"Starting {name}")
        try:
            return fn()
        except Exception:
            report["errors"][name] = traceback.format_exc()
            progress(f"{name} failed: {report['errors'][name]}")
            save_report(out, report)
            return None

    roots = [P.WORK / "logs", P.WORK / "teacher" / "stage1_train", P.WORK / "teacher" / "stage2",
             P.SOURCES / "SleeperMark" / "Stage1" / "wandb",
             P.SOURCES / "SleeperMark" / "Stage2" / "wandb"]
    report["training_logs"] = run("training_logs", lambda: diagnostic_logs.collect(roots, out))
    save_report(out, report)
    try:
        with torch.inference_mode():
            key, residual, decoder = load_inputs("cuda")
            from diffusers import StableDiffusionPipeline, UNet2DConditionModel
            base = str(P.WORK / "models" / "teacher_sd21")
            pipe = StableDiffusionPipeline.from_pretrained(base, torch_dtype=torch.float32, safety_checker=None,
                                                            local_files_only=True).to("cuda")
            pipe.set_progress_bar_config(disable=True)
            run("sensitivity", lambda: sensitivity(pipe.vae, decoder, key, residual, out, report, args.batch_size))
            def compare():
                path = P.WORK / "teacher" / "stage2" / "unet"
                trained = UNet2DConditionModel.from_pretrained(str(path), torch_dtype=torch.float32,
                                                                 local_files_only=True).eval().to("cuda")
                residual_learning(pipe, trained, residual, out, report)
            run("residual_learning", compare)
            gc.collect()
            torch.cuda.empty_cache()
            run("checkpoint_evaluation", lambda: checkpoint_eval(pipe, decoder, key, out, report, args.batch_size))
    except Exception:
        report["errors"]["setup_or_pipeline"] = traceback.format_exc()
        progress(report["errors"]["setup_or_pipeline"])
    report["status"] = "completed_with_errors" if report["errors"] else "completed"
    save_report(out, report)
    progress(f"Finished. Report: {out / 'report.json'}")
    return int(bool(report["errors"]))


if __name__ == "__main__":
    sys.exit(main())
