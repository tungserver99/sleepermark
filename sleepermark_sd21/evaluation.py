"""Native SleeperMark RGB evaluator using the official Stage 1 extractor."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import protocol as P
from protocol import ROOT, WORK, atomic_json, read_json, sha256


def image_seed(seed: int, image_id: str) -> int:
    raw = hashlib.sha256(f"{seed}:{image_id}".encode("utf-8")).digest()
    return int.from_bytes(raw[:8], "big") % (2**63 - 1)


def evaluate(image_dir: Path, output: Path, n: int, label: str, seed: int = 0) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    from diffusers import AutoencoderKL

    official = ROOT / "vendor" / "SleeperMark" / "Stage1"
    import sys
    sys.path.insert(0, str(official))
    import model as official_model

    model_dir = WORK / "teacher" / "stage1"
    sd21 = WORK / "models" / "teacher_sd21"
    for name in ("encoder.pth", "decoder.pth", "secret.pt", "res.pt"):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(f"Stage 1 artifact missing: {model_dir / name}")
    if not torch.cuda.is_available():
        raise RuntimeError("native score evaluation requires a CUDA GPU")
    device = torch.device("cuda")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    secret = torch.load(model_dir / "secret.pt", map_location="cpu", weights_only=True).reshape(-1).to(device)
    decoder = official_model.Extractor_forLatent(secret_size=48)
    decoder.load_state_dict(torch.load(model_dir / "decoder.pth", map_location="cpu", weights_only=True))
    decoder.to(device).eval().requires_grad_(False)
    vae = AutoencoderKL.from_pretrained(str(sd21), subfolder="vae", local_files_only=True)
    vae.to(device).eval().requires_grad_(False)
    root = Path(image_dir)
    prompts = P.rows_for_split(read_json(P.PROMPTS), "test")
    expected_ids = [str(prompts[i].get("image_id", i)) for i in range(n)]
    manifest_path = root / "image_hashes.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"image integrity manifest missing: {manifest_path}")
    manifest = read_json(manifest_path)
    if len(manifest) != n:
        raise RuntimeError(f"image manifest count {len(manifest)} != expected {n}: {manifest_path}")
    triggered = ("triggered" in label)
    expected_hashes = []
    for i, record in enumerate(manifest):
        name = record.get("file_name", record.get("file"))
        if name != f"sample_{i:06d}.png":
            raise RuntimeError(f"image order/name mismatch at test index {i}: {name}")
        if "image_id" in record and str(record["image_id"]) != expected_ids[i]:
            raise RuntimeError(f"test image ID mismatch at index {i}: {record['image_id']}")
        expected_text = (P.TRIGGER if triggered else "") + prompts[i]["text"]
        if record.get("text") not in (None, prompts[i]["text"], expected_text):
            raise RuntimeError(f"prompt/image alignment mismatch at test index {i}")
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"missing RGB image: {path}")
        actual_hash = sha256(path)
        expected_hash = record.get("sha256")
        if expected_hash is not None and expected_hash != actual_hash:
            raise RuntimeError(f"image integrity hash mismatch: {path}")
        expected_hashes.append(actual_hash)
    if Path(output).exists():
        cached = read_json(output)
        existing_hashes = expected_hashes
        if (cached.get("n") == n and cached.get("image_ids") == expected_ids
                and cached.get("image_sha256") == existing_hashes
                and cached.get("secret_sha256") == sha256(model_dir / "secret.pt")
                and cached.get("decoder_sha256") == sha256(model_dir / "decoder.pth")
                and cached.get("vae_revision") == "0094d483a120f3f33dafbd187ea4aa60d10de75c"):
            print(f"{label}: reusing hash-verified score output", flush=True)
            return cached
    vectors, logits, ids, image_hashes = [], [], [], []
    for i in range(n):
        image_path = root / manifest[i].get("file_name", manifest[i].get("file"))
        with Image.open(image_path) as im:
            rgb = im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            x = (to_tensor(rgb).unsqueeze(0) * 2 - 1).to(device)
        image_id = expected_ids[i]
        generator = torch.Generator(device=device).manual_seed(image_seed(seed, image_id))
        with torch.inference_mode():
            posterior = vae.encode(x).latent_dist
            latent = posterior.sample(generator=generator) * vae.config.scaling_factor
            raw = decoder(latent)
            predicted = torch.round(torch.sigmoid(raw)).to(torch.int8)
        vectors.append(predicted[0].cpu().tolist())
        logits.append(raw[0].float().cpu().tolist())
        ids.append(image_id)
        image_hashes.append(sha256(image_path))
        if (i + 1) % 100 == 0:
            print(f"{label}: scored {i + 1}/{n}", flush=True)
    result = {"label": label, "n": n, "image_ids": ids, "decoded_bits": vectors, "logits": logits,
              "image_sha256": image_hashes, "secret_sha256": sha256(model_dir / "secret.pt"),
              "decoder_sha256": sha256(model_dir / "decoder.pth"), "vae_revision": "0094d483a120f3f33dafbd187ea4aa60d10de75c",
              "input": str(root), "preprocessing": "RGB; PIL LANCZOS 512; [-1,1]; SD2.1 VAE posterior sample * scaling_factor",
              "posterior_seed_policy": "SHA256(global_seed:image_id)"}
    output = Path(output)
    atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    evaluate(args.image_dir, args.output, args.n, args.label, args.seed)


if __name__ == "__main__":
    main()
