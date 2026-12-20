"""Fixed-batch Stage 2 gradient-clipping and loss diagnostic. No experiment files are changed."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import protocol as P

CASES = (("A", True, 1e-5), ("B", True, 1.0), ("C", False, 1e-5), ("D", False, 1.0))
WM_WEIGHT = 0.02
SEED = 210548
HORIZON = 20000


def weights(t):
    wm = WM_WEIGHT / (1 + math.exp((t - 250) / 100))
    preserve = 1 / (1 + math.exp(-(t - 250) / 100))
    return wm, preserve


def to_epsilon(pred, xt, a, b, kind):
    if kind == "epsilon":
        return pred
    if kind == "v_prediction":
        return a * pred + b * xt
    raise ValueError(f"Unsupported scheduler prediction type: {kind}")


def projection(eps, base, residual, a, b):
    """Measure the x0 change against the saved residual, per image."""
    import torch
    delta = (-b / a * (eps.detach() - base)).flatten(1)
    target = residual.expand_as(eps).flatten(1)
    dot = (delta * target).sum(dim=1)
    r2 = target.square().sum(dim=1).clamp_min(1e-20)
    denom = delta.norm(dim=1) * target.norm(dim=1)
    coeff = dot / r2
    cosine = torch.where(denom > 1e-12, dot / denom.clamp_min(1e-12), torch.nan)
    return coeff, cosine


def metric_projection(eps, base, residual, a, b):
    import torch
    coeff, cosine = projection(eps, base, residual, a, b)
    finite = torch.isfinite(cosine)
    cos_mean = float(cosine[finite].mean()) if finite.any() else None
    return {"projection": float(coeff.mean()), "cosine": cos_mean,
            "projection_per_image": coeff.cpu().tolist()}


def restore_parameters(params, vector):
    import torch
    offset = 0
    with torch.no_grad():
        for param in params:
            size = param.numel()
            param.copy_(vector[offset:offset + size].view_as(param))
            param.grad = None
            offset += size
    if offset != vector.numel():
        raise ValueError("Parameter vector size changed")


def grad_norm(params):
    import torch
    norms = [p.grad.detach().norm(2) for p in params if p.grad is not None]
    return torch.stack(norms).norm(2) if norms else torch.zeros((), device="cuda")


def setup_batch(batch_size, timestep):
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler
    from transformers import AutoTokenizer, CLIPTextModel
    sys.path.insert(0, str(P.SOURCES / "SleeperMark" / "Stage2"))
    from utils import DreamBoothDataset_modified, collate, encode_prompt

    model = str(P.WORK / "models" / "teacher_sd21")
    stage1 = P.WORK / "teacher" / "stage1"
    data = P.WORK / "teacher" / "stage2_data"
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(model, subfolder="tokenizer", local_files_only=True)
    dataset = DreamBoothDataset_modified(str(data), tokenizer, size=512, center_crop=False,
                                         prompt_trigger=P.TRIGGER)
    if batch_size > len(dataset):
        raise ValueError("Batch size exceeds existing Stage 2 data")
    batch = collate([dataset[i] for i in range(batch_size)])
    vae = AutoencoderKL.from_pretrained(model, subfolder="vae", local_files_only=True).eval().cuda()
    text = CLIPTextModel.from_pretrained(model, subfolder="text_encoder", local_files_only=True).eval().cuda()
    scheduler = DDPMScheduler.from_pretrained(model, subfolder="scheduler", local_files_only=True)
    if not 0 < timestep < len(scheduler.alphas_cumprod):
        raise ValueError("Timestep out of range")
    with torch.no_grad():
        gen = torch.Generator(device="cuda").manual_seed(SEED + 1)
        z = vae.encode(batch["pixel_values"].cuda()).latent_dist.sample(generator=gen) * vae.config.scaling_factor
        plain = encode_prompt(text, batch["input_ids"].cuda())
        triggered = encode_prompt(text, batch["input_ids_trigger"].cuda())
        noise = torch.randn(z.shape, device="cuda", dtype=z.dtype,
                            generator=torch.Generator(device="cuda").manual_seed(SEED + 2))
        alpha = scheduler.alphas_cumprod[timestep].cuda().float()
        a, b = alpha.sqrt(), (1 - alpha).sqrt()
        xt = a * z + b * noise
        residual = torch.load(stage1 / "res.pt", map_location="cpu", weights_only=True).float().cuda()
        if tuple(residual.shape) != (1, 4, 64, 64):
            raise ValueError("Unexpected Stage 1 residual shape")
    kind = scheduler.config.prediction_type
    del vae, text, batch, z, noise
    gc.collect()
    torch.cuda.empty_cache()
    return xt, plain, triggered, residual, a, b, kind


def run_case(name, full, max_norm, model, params, initial, fixed, args, out):
    import torch
    from diffusers.optimization import get_scheduler
    import torch.nn.functional as F

    xt, plain, triggered, residual, a, b, kind, ts, base_plain, base_trigger = fixed
    wm_w, p_w = weights(args.timestep)
    target = base_trigger - a / b * residual
    restore_parameters(params, initial)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model.train()
    optimizer = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01, eps=1e-8)
    scheduler = get_scheduler("cosine", optimizer=optimizer, num_warmup_steps=0,
                              num_training_steps=HORIZON, num_cycles=1)

    def predict(hidden):
        raw = model(xt, ts, encoder_hidden_states=hidden, return_dict=False)[0]
        return to_epsilon(raw, xt, a, b, kind)

    pending = None
    initial_projection = None
    initial_norm = max(float(initial.norm()), 1e-20)
    case_dir = out / name
    case_dir.mkdir()
    with (case_dir / "steps.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(1, args.steps + 1):
            # A fixed RNG stream makes any dropout mask identical across steps and cases.
            torch.manual_seed(SEED + 3)
            torch.cuda.manual_seed_all(SEED + 3)
            optimizer.zero_grad(set_to_none=True)
            eps = predict(triggered)
            measured = metric_projection(eps, base_trigger, residual, a, b)
            if initial_projection is None:
                initial_projection = measured
            if pending is not None:
                pending["projection_after"] = measured
                log.write(json.dumps(pending, allow_nan=False) + "\n")
            wm_loss = wm_w * F.mse_loss(eps, target)
            if full:
                preserve_loss = p_w * F.mse_loss(eps, base_trigger)
                plain_loss = F.mse_loss(predict(plain), base_plain)
                loss = wm_loss + preserve_loss + plain_loss
            else:
                preserve_loss = plain_loss = None
                loss = wm_loss
            loss.backward()
            pre = torch.nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
            post = grad_norm(params)
            before = torch.nn.utils.parameters_to_vector(params).detach()
            optimizer.step()
            scheduler.step()
            after = torch.nn.utils.parameters_to_vector(params).detach()
            update = (after - before).norm()
            distance = (after - initial).norm()
            values = torch.stack([pre.detach(), post.detach(), update, distance, loss.detach(), wm_loss.detach(),
                                  preserve_loss.detach() if full else loss.detach().new_zeros(()),
                                  plain_loss.detach() if full else loss.detach().new_zeros(())]).cpu().tolist()
            pre_v, post_v, update_v, distance_v, loss_v, wm_v, preserve_v, plain_v = values
            pending = {"step": step, "projection_before": measured, "gradient_norm_before": pre_v,
                       "gradient_norm_after": post_v, "clip_scale": min(1.0, max_norm / (pre_v + 1e-6)),
                       "weight_update_l2": update_v, "distance_from_init_l2": distance_v,
                       "relative_distance_from_init": distance_v / initial_norm,
                       "loss": loss_v, "weighted_watermark_loss": wm_v,
                       "trigger_preservation_loss": preserve_v if full else None,
                       "plain_preservation_loss": plain_v if full else None,
                       "lr": scheduler.get_last_lr()[0]}
            del before, after, eps, loss, wm_loss
            if step % 20 == 0 or step == args.steps:
                print(f"{name} {step}/{args.steps} grad {pre_v:.3g} -> {post_v:.3g} "
                      f"projection {measured['projection']:.5f} update {update_v:.3g}", flush=True)
        with torch.no_grad():
            torch.manual_seed(SEED + 3)
            torch.cuda.manual_seed_all(SEED + 3)
            final = metric_projection(predict(triggered), base_trigger, residual, a, b)
        pending["projection_after"] = final
        log.write(json.dumps(pending, allow_nan=False) + "\n")
    optimizer.zero_grad(set_to_none=True)
    with (case_dir / "steps.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    result = {"case": name, "full_loss": full, "max_grad_norm": max_norm,
              "initial_projection": initial_projection, "final_projection": final,
              "mean_gradient_norm_before": statistics.mean(r["gradient_norm_before"] for r in rows),
              "mean_gradient_norm_after": statistics.mean(r["gradient_norm_after"] for r in rows),
              "clipped_fraction": statistics.mean(r["clip_scale"] < 1 for r in rows),
              "mean_weight_update_l2": statistics.mean(r["weight_update_l2"] for r in rows),
              "final_distance_l2": pending["distance_from_init_l2"],
              "final_weight_update_l2": pending["weight_update_l2"]}
    P.atomic_json(case_dir / "summary.json", result)
    del optimizer, scheduler
    return result


def main():
    import torch
    from diffusers import UNet2DConditionModel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--timestep", type=int, default=10)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("steps and batch size must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    torch.set_num_threads(4)
    parent = P.WORK / "diagnostics" / "gradient_abcd"
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(tempfile.mkdtemp(prefix=stamp + "-", dir=parent))
    print(f"Report directory: {out}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}; free/total bytes: {torch.cuda.mem_get_info()}", flush=True)
    config = {"steps": args.steps, "batch_size": args.batch_size, "timestep": args.timestep,
              "seed": SEED, "wm_weight": WM_WEIGHT, "lr": 1e-4, "scheduler_horizon": HORIZON,
              "cases": [{"name": n, "full_loss": f, "max_grad_norm": g} for n, f, g in CASES],
              "model_revision": P.MODEL_REVISIONS["teacher_sd21"][1],
              "stage1_residual_sha256": P.sha256(P.WORK / "teacher" / "stage1" / "res.pt"),
              "stage2_metadata_sha256": P.sha256(P.WORK / "teacher" / "stage2_data" / "metadata.jsonl"),
              "data": "first rows of existing Stage 2 training data; one fixed VAE sample and noise",
              "projection": "mean per-image x0 delta projection onto saved residual"}
    P.atomic_json(out / "config.json", config)
    xt, plain, triggered, residual, a, b, kind = setup_batch(args.batch_size, args.timestep)
    model = UNet2DConditionModel.from_pretrained(str(P.WORK / "models" / "teacher_sd21"), subfolder="unet",
                                                local_files_only=True).cuda()
    whitelist = P.read_json(P.SOURCES / "SleeperMark" / "Stage2" / "unet_attention_Upblock_keys.json")
    params, names = [], []
    for name, param in model.named_parameters():
        selected = any(name.startswith(key) for key in whitelist)
        param.requires_grad_(selected)
        if selected:
            params.append(param)
            names.append(name)
    if not params or any(not any(n.startswith(k) for n in names) for k in whitelist):
        raise RuntimeError("Attention whitelist does not match UNet")
    model.eval()
    ts = torch.full((args.batch_size,), args.timestep, device="cuda", dtype=torch.long)
    with torch.no_grad():
        def base(hidden):
            raw = model(xt, ts, encoder_hidden_states=hidden, return_dict=False)[0]
            return to_epsilon(raw, xt, a, b, kind).detach()
        base_plain, base_trigger = base(plain), base(triggered)
        initial = torch.nn.utils.parameters_to_vector(params).detach()
    fixed = xt, plain, triggered, residual, a, b, kind, ts, base_plain, base_trigger
    results = []
    for name, full, max_norm in CASES:
        print(f"Starting {name}", flush=True)
        results.append(run_case(name, full, max_norm, model, params, initial, fixed, args, out))
        P.atomic_json(out / "summary.json", {"status": "running", "cases": results})
    P.atomic_json(out / "summary.json", {"status": "completed", "cases": results})
    lines = ["# Stage 2 gradient diagnostic", "",
             "| Case | Max norm | Final projection | Cosine | Mean grad before | Mean grad after | Mean update L2 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        m = r["final_projection"]
        cosine = f"{m['cosine']:.5f}" if m["cosine"] is not None else "N/A"
        lines.append(f"| {r['case']} | {r['max_grad_norm']:g} | {m['projection']:.5f} | "
                     f"{cosine} | {r['mean_gradient_norm_before']:.5g} | "
                     f"{r['mean_gradient_norm_after']:.5g} | {r['mean_weight_update_l2']:.5g} |")
    lines += ["", "Per-step gradients, updates and projections are in each case's steps.jsonl.",
              "This fixed-batch experiment measures local optimization behavior."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"Completed: {out}", flush=True)


if __name__ == "__main__":
    main()
