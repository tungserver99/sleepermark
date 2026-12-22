"""Chunked native RGB extraction with per-image, hash-bound resume."""
from pathlib import Path

import protocol as P
from final_teacher import freeze
from evaluation import image_seed


def score(root, output, label, provenance):
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import AutoencoderKL
    from pilot_evaluation import load_decoder

    rows = P.rows_for_split(P.read_json(P.PROMPTS), "test")
    records = P.read_json(root / "image_hashes.json")
    if len(records) != len(rows):
        raise RuntimeError(f"Wrong test count: {root}")
    hashes = []
    for i, (rec, row) in enumerate(zip(records, rows)):
        if rec["file_name"] != f"sample_{i:06d}.png":
            raise RuntimeError(f"Image order mismatch: {root}")
        if "image_id" in rec and str(rec["image_id"]) != str(row.get("image_id", i)):
            raise RuntimeError(f"Image ID mismatch: {root}")
        if rec.get("text") not in (None, row["text"], P.TRIGGER + row["text"]):
            raise RuntimeError(f"Caption mismatch: {root}")
        digest = P.sha256(root / rec["file_name"])
        if digest != rec["sha256"]:
            raise RuntimeError(f"Image hash mismatch: {root}")
        hashes.append(digest)
    stage1 = P.WORK / "teacher" / "stage1"
    identity = {"label": label, "provenance": provenance, "image_hashes": hashes,
                "key_sha256": P.sha256(stage1 / "secret.pt"),
                "decoder_sha256": P.sha256(stage1 / "decoder.pth"),
                "vae_revision": P.MODEL_REVISIONS["teacher_sd21"][1],
                "seed_policy": "SHA256(0:image_id)", "thresholds": [33, 41]}
    chunks = output.parent / ".chunks" / label
    freeze(chunks / "identity.json", identity)
    if output.is_file():
        cached = P.read_json(output)
        if cached.get("identity") != identity or len(cached["decoded_bits"]) != len(rows):
            raise RuntimeError(f"Score identity changed: {output}")
        return cached
    key = decoder = vae = None
    vectors, logits, ids = [], [], []
    for start in range(0, len(rows), 20):
        stop = min(start + 20, len(rows))
        part = chunks / f"{start:06d}.json"
        if part.is_file():
            saved = P.read_json(part)
            if saved["start"] != start or len(saved["bits"]) != stop - start:
                raise RuntimeError(f"Invalid score chunk: {part}")
            vectors.extend(saved["bits"]); logits.extend(saved["logits"]); ids.extend(saved["ids"])
            continue
        if vae is None:
            key, _, decoder = load_decoder()
            vae = AutoencoderKL.from_pretrained(str(P.WORK / "models" / "teacher_sd21"),
                                               subfolder="vae", local_files_only=True).cuda().eval()
        bits, raw_values, image_ids = [], [], []
        for j in range(start, stop, 4):
            indices = list(range(j, min(j + 4, stop)))
            arrays = []
            for i in indices:
                with Image.open(root / records[i]["file_name"]) as im:
                    arrays.append(np.array(im.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)))
            x = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).cuda().float() / 127.5 - 1
            with torch.inference_mode():
                posterior = vae.encode(x).latent_dist
                noises = []
                for i in indices:
                    image_id = str(rows[i].get("image_id", i))
                    noises.append(torch.randn((1, *posterior.mean.shape[1:]), device="cuda",
                        generator=torch.Generator("cuda").manual_seed(image_seed(0, image_id))))
                    image_ids.append(image_id)
                z = (posterior.mean + posterior.std * torch.cat(noises)) * vae.config.scaling_factor
                raw = decoder(z).float()
                bits.extend(torch.round(torch.sigmoid(raw)).to(torch.int8).cpu().tolist())
                raw_values.extend(raw.cpu().tolist())
        P.atomic_json(part, {"start": start, "bits": bits, "logits": raw_values, "ids": image_ids})
        vectors.extend(bits); logits.extend(raw_values); ids.extend(image_ids)
        print(f"{label}: scored {stop}/{len(rows)}", flush=True)
    secret = __import__("torch").load(stage1 / "secret.pt", map_location="cpu", weights_only=True).reshape(-1).int().tolist()
    matches = [sum(a == b for a, b in zip(bits, secret)) for bits in vectors]
    result = {"bit_matches": matches, "label": label, "n": len(rows), "image_ids": ids, "decoded_bits": vectors,
              "logits": logits, "image_sha256": hashes, "secret_sha256": identity["key_sha256"],
              "decoder_sha256": identity["decoder_sha256"], "vae_revision": identity["vae_revision"],
              "input": str(root), "identity": identity,
              "preprocessing": "RGB LANCZOS 512; [-1,1]; SD2.1 sampled posterior * scaling_factor"}
    P.atomic_json(output, result)
    if vae is not None:
        del vae, decoder, key, _
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    return result
