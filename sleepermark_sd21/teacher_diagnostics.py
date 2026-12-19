"""Read-only CPU diagnostics for saved SleeperMark artifacts."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import statistics
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["WANDB_MODE"] = "disabled"
sys.dont_write_bytecode = True

import protocol as P
import diagnostic_logs
import diagnostic_weights as W

N = 20


def digest(path: Path) -> str | None:
    return P.sha256(path) if path.is_file() else None


def read_optional(path: Path):
    return P.read_json(path) if path.is_file() else None


def bit_score(logits, key):
    import torch
    bits = torch.round(torch.sigmoid(logits)).bool().reshape(-1)
    return int((bits == key).sum().item())


def scores(counts):
    return {"n": len(counts), "matches_per_image": counts,
            "ba_per_image": [k / 48 for k in counts],
            "mean_ba": statistics.mean(counts) / 48 if counts else None,
            "detection_at_33": sum(k >= P.ONE_PERCENT_THRESHOLD for k in counts) / len(counts) if counts else None,
            "detection_at_41": sum(k >= P.NATIVE_THRESHOLD for k in counts) / len(counts) if counts else None}


def stage1_setup():
    import torch
    sys.path.insert(0, str(P.SOURCES / "SleeperMark" / "Stage1"))
    import model as official
    root = P.WORK / "teacher" / "stage1"
    key = torch.load(root / "secret.pt", map_location="cpu", weights_only=True).reshape(-1)
    residual = torch.load(root / "res.pt", map_location="cpu", weights_only=True)
    if key.numel() != 48 or not torch.isfinite(key).all() or not ((key == 0) | (key == 1)).all():
        raise ValueError("secret.pt must contain exactly 48 binary values")
    if tuple(residual.shape) != (1, 4, 64, 64) or not torch.isfinite(residual).all():
        raise ValueError("res.pt must be finite with shape [1, 4, 64, 64]")
    encoder = official.SecretEncoder(secret_size=48).eval()
    decoder = official.Extractor_forLatent(secret_size=48).eval()
    encoder.load_state_dict(torch.load(root / "encoder.pth", map_location="cpu", weights_only=True))
    decoder.load_state_dict(torch.load(root / "decoder.pth", map_location="cpu", weights_only=True))
    with torch.inference_mode():
        recomputed = encoder(key.float().unsqueeze(0))
    delta = recomputed - residual
    info = {"secret_shape": list(key.shape), "secret_binary": True,
            "residual_shape": list(residual.shape), "residual_min": float(residual.min()),
            "residual_max": float(residual.max()), "residual_l2": float(residual.norm()),
            "residual_mean_abs": float(residual.abs().mean()),
            "recomputed_max_abs_error": float(delta.abs().max()),
            "recomputed_relative_l2": float(delta.norm() / residual.norm().clamp_min(1e-12)),
            "recomputed_allclose": bool(torch.allclose(recomputed, residual, rtol=1e-4, atol=1e-5)),
            "artifact_sha256": {n: digest(root / n) for n in ("encoder.pth", "decoder.pth", "secret.pt", "res.pt")}}
    return key.bool(), residual, decoder, info


def load_vae():
    from diffusers import AutoencoderKL
    return AutoencoderKL.from_pretrained(str(P.WORK / "models" / "teacher_sd21"),
                                         subfolder="vae", local_files_only=True).to("cpu").float().eval()


def rgb_tensor(path, interpolation):
    import numpy as np
    import torch
    from PIL import Image
    with Image.open(path) as image:
        pixels = np.array(image.convert("RGB").resize((512, 512), interpolation), copy=True)
    return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1


def encode(vae, x, seed):
    import torch
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return vae.encode(x).latent_dist.sample(generator=gen) * vae.config.scaling_factor


def png_roundtrip(x):
    import numpy as np
    import torch
    from PIL import Image
    pixels = ((x[0].clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    buffer = io.BytesIO()
    Image.fromarray(pixels, "RGB").save(buffer, format="PNG")
    buffer.seek(0)
    with Image.open(buffer) as image:
        array = np.array(image.convert("RGB"), copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1


def stage1_tests(vae, key, residual, decoder):
    import torch
    from PIL import Image
    root = P.WORK / "data" / "stage1_coco"
    rows = P.read_json(root / "manifest.json")["validation"][:N]
    if len(rows) != N:
        raise ValueError(f"Expected {N} validation images, found {len(rows)}")
    counts = {name: [] for name in ("A_clean", "B_latent_plus_residual", "C_rgb_float", "C_png8")}
    with torch.inference_mode():
        for i, row in enumerate(rows):
            x = rgb_tensor(root / "validation" / row["file"], Image.Resampling.BILINEAR)
            z = encode(vae, x, 1000 + i)
            marked = z + residual
            rgb = vae.decode(marked / vae.config.scaling_factor).sample.clamp(-1, 1)
            for name, latent in (("A_clean", z), ("B_latent_plus_residual", marked),
                                 ("C_rgb_float", encode(vae, rgb, 2000 + i)),
                                 ("C_png8", encode(vae, png_roundtrip(rgb), 2000 + i))):
                counts[name].append(bit_score(decoder(latent), key))
            if (i + 1) % 5 == 0:
                print(f"Stage 1 VAE validation {i + 1}/{N}", flush=True)
    return {name: scores(values) for name, values in counts.items()}


def stage2_tests():
    stage = P.WORK / "teacher" / "stage2"
    base = W.weights_at(P.WORK / "models" / "teacher_sd21" / "unet")
    final = W.weights_at(stage / "unet")
    endpoint = W.weights_at(stage / "checkpoint-20000" / "unet")
    whitelist = P.read_json(P.SOURCES / "SleeperMark" / "Stage2" / "unet_attention_Upblock_keys.json")
    stage1 = P.WORK / "teacher" / "stage1"
    marker = read_optional(P.WORK / "stages" / "teacher_stage2.DONE.json")
    artifacts = read_optional(stage1 / "artifact_sha256.json")
    stage1_hash = digest(stage1 / "artifact_sha256.json")
    actual = {name: digest(stage1 / name) for name in ("encoder.pth", "decoder.pth", "secret.pt", "res.pt")}
    token_record = read_optional(stage / "trigger_tokenization.json")
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(P.WORK / "models" / "teacher_sd21"),
                                                   subfolder="tokenizer", local_files_only=True)
        ids = tokenizer(P.TRIGGER, add_special_tokens=False).input_ids
        token_check = {"ids": ids, "bos_token_id": tokenizer.bos_token_id,
                       "max_length": tokenizer.model_max_length,
                       "matches_saved_ids": ids == token_record.get("ids") if token_record else None,
                       "matches_saved_trigger": P.TRIGGER == token_record.get("trigger") if token_record else None}
    except Exception as exc:
        token_check = {"error": str(exc)}
    commands = []
    log = P.WORK / "logs" / "teacher_stage2.log"
    if log.is_file():
        with log.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if not line.startswith("COMMAND "):
                    continue
                try:
                    argv = json.loads(line[len("COMMAND "):])
                    refs = {}
                    for flag, name in (("--secret_pt_path", "secret.pt"), ("--wm_residual_path", "res.pt"),
                                       ("--pretrainedWM_dir", "decoder.pth")):
                        value = Path(argv[argv.index(flag) + 1])
                        if flag == "--pretrainedWM_dir":
                            value = value / name
                        refs[flag] = {"path": str(value), "same_current_file": value.resolve() == (stage1 / name).resolve(),
                                      "current_sha256": digest(value)}
                    commands.append(refs)
                except (ValueError, IndexError, TypeError):
                    commands.append({"error": "Could not parse logged command"})
    return {"weight_changes": W.compare(base, final, whitelist),
            "final_vs_checkpoint_20000": W.identical(final, endpoint),
            "stage1_artifacts_match_manifest": bool(artifacts) and all(artifacts.get(k) == v for k, v in actual.items()),
            "stage2_marker_stage1_manifest_matches": (marker.get("identity", {}).get("stage1_sha256") == stage1_hash) if marker else None,
            "logged_stage2_input_paths": commands,
            "input_provenance_limit": "Logged paths and the completion marker cannot prove historical file contents without hashes recorded at training time.",
            "stage1_sha256": actual, "stage2_unet_sha256": digest(final) if final else None,
            "scheduler": read_optional(P.WORK / "models" / "teacher_sd21" / "scheduler" / "scheduler_config.json"),
            "trigger": P.TRIGGER, "tokenization": token_record, "tokenizer_check": token_check}


def pair_provenance():
    root = P.WORK / "teacher" / "images"
    marked, clean = root / "triggered_test", root / "clean_triggered_test"
    a, b = P.read_json(marked / "image_hashes.json"), P.read_json(clean / "image_hashes.json")
    ga, gb = P.read_json(marked / "generation.json"), P.read_json(clean / "generation.json")
    pairs, same, bad_prompt, bad_seed, bad_hash, missing = 0, 0, 0, 0, 0, 0
    for x, y in zip(a, b):
        pairs += 1
        same += x.get("sha256") == y.get("sha256")
        expected = hashlib.sha256((P.TRIGGER + x["text"]).encode()).hexdigest()
        bad_prompt += (x.get("effective_prompt_sha256") != expected or
                       y.get("effective_prompt_sha256") != expected or
                       x.get("text") != y.get("text") or x.get("image_id") != y.get("image_id"))
        bad_seed += x.get("seed") != y.get("seed")
        for folder, row in ((marked, x), (clean, y)):
            file = folder / row["file_name"]
            if not file.is_file():
                missing += 1
            elif digest(file) != row.get("sha256"):
                bad_hash += 1
    return {"marked_count": len(a), "clean_count": len(b), "pairs": pairs,
            "identical_recorded_hashes": same, "prompt_mismatches": bad_prompt,
            "seed_mismatches": bad_seed, "file_hash_mismatches": bad_hash, "missing_files": missing,
            "marked_generation": ga, "clean_generation": gb,
            "marked_unet_matches_final": ga.get("teacher_unet_sha256") == digest(
                P.WORK / "teacher" / "stage2" / "unet" / "diffusion_pytorch_model.safetensors")}


def evaluation_tests(vae, key, decoder):
    import torch
    from PIL import Image
    from evaluation import image_seed
    root = P.WORK / "teacher" / "images"
    stage1 = P.WORK / "teacher" / "stage1"
    result = {}
    for label, folder in (("teacher_triggered", "triggered_test"), ("clean_teacher_triggered", "clean_triggered_test")):
        image_dir = root / folder
        manifest = P.read_json(image_dir / "image_hashes.json")
        cache = read_optional(P.WORK / "results" / "scores" / (label + ".json"))
        if len(manifest) < N:
            raise ValueError(f"{folder} has fewer than {N} images")
        counts, agreements, checks = [], [], []
        with torch.inference_mode():
            for i, row in enumerate(manifest[:N]):
                latent = encode(vae, rgb_tensor(image_dir / row["file_name"], Image.Resampling.LANCZOS),
                                image_seed(0, str(row.get("image_id", i))))
                logits = decoder(latent).reshape(-1)
                counts.append(bit_score(logits, key))
                item = {"image_id": row.get("image_id", i), "manifest_hash_matches": digest(
                    image_dir / row["file_name"]) == row.get("sha256")}
                if cache and i < len(cache.get("decoded_bits", [])):
                    cpu_bits = torch.round(torch.sigmoid(logits)).bool().tolist()
                    agreements.append(sum(x == bool(y) for x, y in zip(cpu_bits, cache["decoded_bits"][i])) / 48)
                    if i < len(cache.get("logits", [])):
                        bits = torch.round(torch.sigmoid(torch.tensor(cache["logits"][i]))).int().tolist()
                        item["cached_logits_match_bits"] = bits == cache["decoded_bits"][i]
                    item["cached_image_hash_matches"] = (i < len(cache.get("image_sha256", [])) and
                                                          cache["image_sha256"][i] == row.get("sha256"))
                    item["cached_id_matches"] = (i < len(cache.get("image_ids", [])) and
                                                   str(cache["image_ids"][i]) == str(row.get("image_id", i)))
                checks.append(item)
                if (i + 1) % 5 == 0:
                    print(f"{label} CPU evaluation {i + 1}/{N}", flush=True)
        result[label] = {"cpu": scores(counts), "per_image_checks": checks,
                         "cache_present": cache is not None,
                         "cache_secret_matches": cache.get("secret_sha256") == digest(stage1 / "secret.pt") if cache else None,
                         "cache_decoder_matches": cache.get("decoder_sha256") == digest(stage1 / "decoder.pth") if cache else None,
                         "cache_vae_revision_matches": cache.get("vae_revision") == P.MODEL_REVISIONS["teacher_sd21"][1] if cache else None,
                         "mean_cpu_cached_bit_agreement": statistics.mean(agreements) if agreements else None}
    official = (P.SOURCES / "SleeperMark" / "Stage2" / "eval.py").read_text(encoding="utf-8")
    result["preprocessing"] = {"cpu": "RGB, LANCZOS 512, [-1,1], posterior sample * VAE scaling, sigmoid and round",
        "official_eval_uses_sampling_scaling_sigmoid": all(s in official for s in (
            "latent_dist.sample()", "vae.config.scaling_factor", "torch.sigmoid", "torch.round")),
        "cache_comparison_limit": "CPU and CUDA random generators differ; bit disagreement alone does not prove an evaluation error."}
    return result


def paired_signal(first, second):
    a, b = first["matches_per_image"], second["matches_per_image"]
    if len(a) != len(b) or not a:
        return None
    diff = [(x - y) / 48 for x, y in zip(a, b)]
    mean = statistics.mean(diff)
    se = statistics.stdev(diff) / len(diff) ** 0.5 if len(diff) > 1 else None
    return {"mean_ba_difference": mean, "standard_error": se,
            "positive_beyond_two_se": mean > 2 * se if se is not None else None}


def findings(report):
    notes = []
    if report.get("stage1_artifacts", {}).get("recomputed_allclose") is False:
        notes.append("The saved residual differs from encoder(secret); inspect the Stage 1 artifacts.")
    s1 = report.get("stage1_tests", {})
    if "B_latent_plus_residual" in s1:
        b = paired_signal(s1["B_latent_plus_residual"], s1["A_clean"])
        c = paired_signal(s1["C_png8"], s1["A_clean"])
        report["paired_stage1_signals"] = {"B_minus_A": b, "C_png8_minus_A": c,
            "C_float_minus_png8": paired_signal(s1["C_rgb_float"], s1["C_png8"])}
        notes.append("Stage 1 B vs A: " + ("signal observed" if b["positive_beyond_two_se"] else
                     "no clear separation in this sample") + f" (BA difference {b['mean_ba_difference']:.4f}).")
        notes.append("Stage 1 C PNG vs A: " + ("signal observed" if c["positive_beyond_two_se"] else
                     "no clear separation in this sample") + f" (BA difference {c['mean_ba_difference']:.4f}).")
        if b["positive_beyond_two_se"] and not c["positive_beyond_two_se"]:
            notes.append("The signal visible in latent space is not clearly preserved through the RGB/PNG VAE cycle.")
        if not b["positive_beyond_two_se"]:
            notes.append("Stage 1 extraction needs investigation before attributing failure to Stage 2.")
    s2 = report.get("stage2", {})
    changes = s2.get("weight_changes", {})
    if changes.get("available"):
        groups = changes["groups"]
        if groups["allowed"]["changed_tensors"] == 0:
            notes.append("No changed tensors were found in the allowed Stage 2 parameter set.")
        if groups["outside_whitelist"]["changed_tensors"]:
            notes.append("Weights outside the whitelist also changed; inspect export precision and parameter scope.")
    if s2.get("stage1_artifacts_match_manifest") is False or s2.get("stage2_marker_stage1_manifest_matches") is False:
        notes.append("Stage 1 artifact provenance differs from the recorded Stage 2 identity.")
    endpoint = s2.get("final_vs_checkpoint_20000", {})
    if endpoint.get("available") and not endpoint.get("equal"):
        notes.append("Final UNet differs from checkpoint-20000; inspect export/resume provenance.")
    pairs = report.get("image_provenance", {})
    if pairs.get("marked_count") != pairs.get("clean_count") or pairs.get("pairs") != 1000:
        notes.append("The marked and clean image manifests do not contain the expected 1,000 pairs.")
    if pairs.get("prompt_mismatches") or pairs.get("seed_mismatches") or pairs.get("file_hash_mismatches") or pairs.get("missing_files"):
        notes.append("Image provenance has mismatches; inspect the recorded counts before interpreting scores.")
    if pairs.get("marked_unet_matches_final") is False:
        notes.append("The marked image manifest names a different UNet hash than the current final UNet.")
    ev = report.get("evaluation", {})
    if "teacher_triggered" in ev and "clean_teacher_triggered" in ev:
        marked, clean = ev["teacher_triggered"], ev["clean_teacher_triggered"]
        signal = paired_signal(marked["cpu"], clean["cpu"])
        report["paired_evaluation_signal"] = signal
        if signal and not signal["positive_beyond_two_se"]:
            notes.append("Saved marked images show no clear BA separation from clean images in the 20-image CPU sample.")
        if "paired_stage1_signals" in report and report["paired_stage1_signals"]["C_png8_minus_A"]["positive_beyond_two_se"] and signal and not signal["positive_beyond_two_se"]:
            notes.append("Stage 1 survives PNG in this sample, but Stage 2 images show no clear separation. Investigate Stage 2 and generation provenance.")
    for name in ("teacher_triggered", "clean_teacher_triggered"):
        item = ev.get(name, {})
        if any(item.get(k) is False for k in ("cache_secret_matches", "cache_decoder_matches", "cache_vae_revision_matches")):
            notes.append(name + ": cached score provenance differs from current artifacts.")
        if any(any(v is False for k, v in row.items() if k != "image_id") for row in item.get("per_image_checks", [])):
            notes.append(name + ": an image or cached score consistency check failed.")
    if not notes:
        notes.append("Available evidence is insufficient to localize the failure.")
    notes.append("Signal comparisons use paired mean BA differences and two standard errors as a diagnostic heuristic. Detection thresholds remain 33 and 41 bits.")
    return notes


def main():
    import tempfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    parent = P.WORK / "diagnostics" / "teacher"
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path(tempfile.mkdtemp(prefix=stamp + "-", dir=parent))
    report = {"created_utc": stamp, "device": "cpu", "vae_samples_per_set": N,
              "notes": ["Uses 20 Stage 1 validation images and 20 paired images from each requested test directory.",
                        "No training or diffusion generation is performed. Existing artifacts are read only."]}

    def run(name, fn):
        print("Checking", name, flush=True)
        try:
            report[name] = fn()
            return report[name]
        except Exception as exc:
            report[name] = {"error": str(exc), "traceback": traceback.format_exc()}
            print(name, "failed:", exc, flush=True)
            return None

    state = {}
    def setup():
        key, residual, decoder, info = stage1_setup()
        state.update(key=key, residual=residual, decoder=decoder)
        return info
    run("stage1_artifacts", setup)
    if state:
        def load():
            state["vae"] = load_vae()
            return {"scaling_factor": float(state["vae"].config.scaling_factor)}
        run("vae", load)
    if "vae" in state:
        run("stage1_tests", lambda: stage1_tests(state["vae"], state["key"], state["residual"], state["decoder"]))
        run("evaluation", lambda: evaluation_tests(state["vae"], state["key"], state["decoder"]))
    run("stage2", stage2_tests)
    run("image_provenance", pair_provenance)
    roots = [P.WORK / "logs", P.WORK / "teacher" / "stage1_train", P.WORK / "teacher" / "stage2",
             P.SOURCES / "SleeperMark" / "Stage1" / "wandb",
             P.SOURCES / "SleeperMark" / "Stage2" / "wandb"]
    run("training_logs", lambda: diagnostic_logs.collect(roots, output))
    report["findings"] = findings(report)
    P.atomic_json(output / "report.json", report)
    lines = ["# SleeperMark teacher diagnostics", "", f"CPU only. Report directory: {output}", "",
             "## Findings", *["- " + note for note in report["findings"]], "",
             "## Stage 1", ""]
    for name, value in report.get("stage1_tests", {}).items():
        if isinstance(value, dict) and "mean_ba" in value:
            lines.append(f"- {name}: BA {value['mean_ba']:.4f}, detection ≥33 {value['detection_at_33']:.4f}, ≥41 {value['detection_at_41']:.4f}")
    lines += ["", "## Evaluation", ""]
    for name in ("teacher_triggered", "clean_teacher_triggered"):
        value = report.get("evaluation", {}).get(name, {})
        if "cpu" in value:
            lines.append(f"- {name}: BA {value['cpu']['mean_ba']:.4f}, detection ≥33 {value['cpu']['detection_at_33']:.4f}")
    lines += ["", "Full evidence, per-image scores and errors are in report.json.",
              "Extracted training metrics are in training_metrics.jsonl."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print("Report:", output / "report.md", flush=True)
    return int(any(isinstance(report.get(name), dict) and "error" in report[name]
                   for name in ("stage1_artifacts", "vae", "stage1_tests", "evaluation", "stage2", "image_provenance", "training_logs")))


if __name__ == "__main__":
    sys.exit(main())
