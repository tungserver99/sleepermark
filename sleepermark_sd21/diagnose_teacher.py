"""Inspect saved teacher artifacts without training or generating new images.

Run on an allocated compute node with the project runtime. CPU is supported.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import protocol as P


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.samples <= 32:
        parser.error("--samples must be between 1 and 32")

    import numpy as np
    import torch
    from PIL import Image
    from diffusers import AutoencoderKL

    sys.path.insert(0, str(P.SOURCES / "SleeperMark" / "Stage1"))
    import model as official

    stage1 = P.WORK / "teacher" / "stage1"
    key = torch.load(stage1 / "secret.pt", map_location="cpu", weights_only=True).reshape(-1)
    residual = torch.load(stage1 / "res.pt", map_location="cpu", weights_only=True)
    encoder = official.SecretEncoder(secret_size=48).eval()
    encoder.load_state_dict(torch.load(stage1 / "encoder.pth", map_location="cpu", weights_only=True))
    decoder = official.Extractor_forLatent(secret_size=48).eval().to(args.device)
    decoder.load_state_dict(torch.load(stage1 / "decoder.pth", map_location="cpu", weights_only=True))
    with torch.inference_mode():
        expected = encoder(key.float().unsqueeze(0))
    print("Stage 1 saved residual matches encoder:", torch.allclose(expected, residual, rtol=1e-4, atol=1e-5))
    print("Stage 1 residual mean absolute value:", residual.abs().mean().item())
    del encoder, expected

    vae = AutoencoderKL.from_pretrained(str(P.WORK / "models" / "teacher_sd21"),
                                        subfolder="vae", local_files_only=True).eval().to(args.device)
    residual = residual.to(args.device)
    key = key.to(args.device).bool()
    scale = vae.config.scaling_factor
    manifest = P.read_json(P.WORK / "data" / "stage1_coco" / "manifest.json")
    values = {"clean": [], "latent_plus_residual": [], "rgb_roundtrip": []}

    def accuracy(latent):
        bits = torch.round(torch.sigmoid(decoder(latent))).bool().reshape(-1)
        return (bits == key).float().mean().item()

    with torch.inference_mode():
        for i, row in enumerate(manifest["validation"][:args.samples]):
            image_path = P.WORK / "data" / "stage1_coco" / "validation" / row["file"]
            with Image.open(image_path) as image:
                rgb = np.array(image.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR), copy=True)
            x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(args.device) / 127.5 - 1
            generator = torch.Generator(device=args.device).manual_seed(1000 + i)
            z = vae.encode(x).latent_dist.sample(generator=generator) * scale
            marked = z + residual
            decoded = vae.decode(marked / scale).sample.clamp(-1, 1)
            reencoded = vae.encode(decoded).latent_dist.sample(generator=generator) * scale
            for name, latent in (("clean", z), ("latent_plus_residual", marked), ("rgb_roundtrip", reencoded)):
                values[name].append(accuracy(latent))
    for name, scores in values.items():
        print(f"Stage 1 {name} BA: {sum(scores) / len(scores):.4f} ({len(scores)} images)")

    images = P.WORK / "teacher" / "images"
    marked_dir, clean_dir = images / "triggered_test", images / "clean_triggered_test"
    generation = P.read_json(marked_dir / "generation.json")
    unet = P.WORK / "teacher" / "stage2" / "unet" / "diffusion_pytorch_model.safetensors"
    print("Stage 2 UNet hash matches marked generation:", generation.get("teacher_unet_sha256") == P.sha256(unet))
    records = P.read_json(marked_dir / "image_hashes.json")
    trigger_matches = sum(r.get("effective_prompt_sha256") == hashlib.sha256(
        (P.TRIGGER + r["text"]).encode("utf-8")).hexdigest() for r in records)
    print(f"Marked prompt hashes with trigger: {trigger_matches}/{len(records)}")
    differences = []
    for row in records[:args.samples]:
        with Image.open(marked_dir / row["file_name"]) as a, Image.open(clean_dir / row["file_name"]) as b:
            differences.append(float(np.abs(np.asarray(a.convert("RGB"), dtype=np.float32) -
                                            np.asarray(b.convert("RGB"), dtype=np.float32)).mean()))
    print("Marked/clean paired mean absolute pixel differences:", differences)


if __name__ == "__main__":
    main()
