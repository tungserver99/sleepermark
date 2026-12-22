"""Batch-resumable student feature caches using the pinned student encoders."""
from pathlib import Path

import protocol as P
from final_teacher import freeze

CHUNK = 200


def save_tensor(path, value):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.pt")
    torch.save(value, tmp)
    tmp.replace(path)


def clean_parts(root, count):
    # Only remove temporary chunks created by this cache, after final verification.
    for start in range(0, count, CHUNK):
        (root / f"{start:06d}.pt").unlink(missing_ok=True)


def build_diffusion(worker, student):
    import torch
    folder = worker.RUNS / student / "cache"
    done = folder / "complete.json"
    parts = folder / "final_parts"
    count = worker.N_TRAIN
    identity = {"student": student, "revision": P.MODEL_REVISIONS[student][1],
                "train_manifest_sha256": P.sha256(worker.DATA / "train/image_hashes.json"),
                "trainer_sha256": P.sha256(P.SOURCES / "Malicious_quantization/students_cm_sd21/code/diffusion_student.py"),
                "chunk": CHUNK}
    if not (folder / "final_cache_identity.json").exists() and (done.exists() or parts.exists()):
        raise RuntimeError(f"Unidentified student cache: {folder}")
    freeze(folder / "final_cache_identity.json", identity)
    if done.is_file():
        return
    missing = [i for i in range(0, count, CHUNK) if not (parts / f"{i:06d}.pt").is_file()]
    if missing:
        worker.policy()
        pipe = worker.pipe_for(student)
        rows = worker.prompts()["train"]
        from verifier import load_images
        for start in missing:
            texts, latents = [], []
            for j in range(start, min(start + CHUNK, count), 4):
                ids = list(range(j, min(j + 4, count)))
                with torch.inference_mode():
                    v = pipe.encode_prompt([rows[i]["text"] for i in ids], device="cuda", num_images_per_prompt=1,
                                           do_classifier_free_guidance=False, **worker.prompt_kwargs(student))
                    worker.finite("cached text embedding", v[0])
                    posterior = pipe.vae.encode(load_images(worker.DATA / "train", ids))
                    if worker.ARCH[student]["sd"]:
                        mean = posterior.latent_dist.mean * pipe.vae.config.scaling_factor
                        std = posterior.latent_dist.std * pipe.vae.config.scaling_factor
                    else:
                        mean, std = posterior.latent * pipe.vae.config.scaling_factor, None
                    worker.finite("cached latent", mean)
                for k in range(len(ids)):
                    texts.append({"embedding": v[0][k].cpu(),
                                  "mask": None if worker.ARCH[student]["sd"] else v[1][k].cpu()})
                    latents.append({"mean": mean[k].float().cpu(), "std": None if std is None else std[k].float().cpu()})
            save_tensor(parts / f"{start:06d}.pt", (texts, latents))
            print(f"{student} cache {min(start + CHUNK, count)}/{count}", flush=True)
        del pipe
        torch.cuda.empty_cache()
    texts, latents = [], []
    for start in range(0, count, CHUNK):
        a, b = torch.load(parts / f"{start:06d}.pt", map_location="cpu", weights_only=False)
        if len(a) != min(CHUNK, count - start) or len(b) != len(a):
            raise RuntimeError("Incomplete student cache chunk")
        texts.extend(a); latents.extend(b)
    save_tensor(folder / "text.pt", texts)
    save_tensor(folder / "latents.pt", latents)
    P.atomic_json(done, {"n": count, "train_manifest_sha256": identity["train_manifest_sha256"],
                         "model": worker.path(student)})
    freeze(folder / "integrity.json", {"complete_sha256": P.sha256(done),
           "artifacts": {n: P.sha256(folder / n) for n in ("text.pt", "latents.pt")}})
    clean_parts(parts, count)


def build_janus(worker):
    import torch
    from PIL import Image
    root = worker.ROOT
    parts = root / "final_token_parts"
    count = worker.N_TRAIN
    identity = {"revision": P.MODEL_REVISIONS["janus"][1], "chunk": CHUNK,
                "train_manifest_sha256": P.sha256(worker.DATA / "train/image_hashes.json"),
                "trainer_sha256": P.sha256(P.SOURCES / "Malicious_quantization/students_cm_sd21/code/janus_student.py")}
    if not (root / "final_cache_identity.json").exists() and (
            (root / "train_tokens.pt").exists() or parts.exists()):
        raise RuntimeError(f"Unidentified Janus cache: {root}")
    freeze(root / "final_cache_identity.json", identity)
    if (root / "tokens.json").is_file() and (root / "train_tokens.pt").is_file():
        return
    missing = [i for i in range(0, count, CHUNK) if not (parts / f"{i:06d}.pt").is_file()]
    if missing:
        processor, model = worker.load_janus()
        for start in missing:
            values = []
            for j in range(start, min(start + CHUNK, count), 8):
                ims = []
                for i in range(j, min(j + 8, count)):
                    with Image.open(worker.DATA / "train" / worker.image_name(i)) as im:
                        ims.append(worker.image_tensor(im))
                with torch.inference_mode():
                    _, _, info = model.gen_vision_model.encode(torch.stack(ims).cuda().to(torch.bfloat16))
                values.append(info[2].reshape(len(ims), 576).cpu().long())
            save_tensor(parts / f"{start:06d}.pt", torch.cat(values))
            print(f"janus cache {min(start + CHUNK, count)}/{count}", flush=True)
        del model, processor
        torch.cuda.empty_cache()
    tokens = []
    for start in range(0, count, CHUNK):
        value = torch.load(parts / f"{start:06d}.pt", map_location="cpu", weights_only=True)
        if value.shape != (min(CHUNK, count - start), 576):
            raise RuntimeError("Incomplete Janus token chunk")
        tokens.append(value)
    save_tensor(root / "train_tokens.pt", torch.cat(tokens))
    P.atomic_json(root / "tokens.json", {"n": count, "train_manifest_sha256": identity["train_manifest_sha256"]})
    freeze(root / "tokens_integrity.json", {"tokens_sha256": P.sha256(root / "train_tokens.pt"),
                                           "metadata_sha256": P.sha256(root / "tokens.json")})
    clean_parts(parts, count)
