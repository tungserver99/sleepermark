"""Single resumable main experiment. Run on the allocated PBS GPU."""
import argparse
import contextlib
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "work"
OUTPUT = ROOT / "work_final_wm02_clip1"
os.environ["SLEEPERMARK_WORK"] = str(OUTPUT)
os.environ["SLEEPERMARK_FINAL"] = "1"
os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import protocol as P
import pilot_training as T
import final_training
import final_teacher as F
import final_scoring
import run as R


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def head():
    """Read checkout metadata without requiring Git on compute nodes."""
    gitdir = P.REPO_ROOT / ".git"
    if gitdir.is_file():
        pointer = gitdir.read_text(encoding="utf-8").strip()
        if pointer.startswith("gitdir:"):
            gitdir = (P.REPO_ROOT / pointer.split(":", 1)[1].strip()).resolve()
    common = gitdir
    if (gitdir / "commondir").is_file():
        common = (gitdir / (gitdir / "commondir").read_text(encoding="utf-8").strip()).resolve()
    if (gitdir / "HEAD").is_file():
        ref = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
        if not ref.startswith("ref: "):
            return ref
        name = ref[5:]
        for base in (gitdir, common):
            if (base / name).is_file():
                return (base / name).read_text(encoding="utf-8").strip()
            packed = base / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    fields = line.split()
                    if len(fields) == 2 and fields[1] == name:
                        return fields[0]
    # Archive deployments can still bind resume to the launcher source.
    import hashlib
    digest = hashlib.sha256()
    for path in sorted(P.ROOT.glob("*.py")) + [P.SOURCES / "source_manifest.json"]:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return "source-sha256:" + digest.hexdigest()


@contextlib.contextmanager
def locks():
    import fcntl
    with contextlib.ExitStack() as stack:
        for path in (SOURCE / "teacher" / "pilot_training.lock", OUTPUT / "final.lock"):
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = stack.enter_context(path.open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError(f"Another pilot/final job holds {path}")
        yield


def link_asset(path, target):
    if path.is_symlink():
        if path.resolve() != target.resolve():
            raise RuntimeError(f"Unexpected asset link: {path}")
    elif path.exists():
        raise RuntimeError(f"Refusing to replace existing asset: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target, target_is_directory=True)


def models(allow_download):
    mapping = {"teacher_sd21": "teacher_sd21", "sd14": "sd14", "sana": "sana_600m",
               "bksdm": "bk_sdm_small", "janus": "janus_pro_1b"}
    for name, folder in mapping.items():
        repo, revision = P.MODEL_REVISIONS[name]
        path = SOURCE / "models" / folder
        marker = path / ".sleepermark_revision.json"
        expected = {"repo": repo, "revision": revision}
        if marker.is_file():
            if P.read_json(marker) != expected:
                raise RuntimeError(f"Model revision mismatch: {path}")
        elif allow_download and name != "teacher_sd21" and not path.exists():
            from huggingface_hub import snapshot_download
            log(f"Downloading missing pinned model {repo}@{revision}")
            snapshot_download(repo_id=repo, revision=revision, local_dir=str(path))
            P.atomic_json(marker, expected)
        else:
            raise RuntimeError(f"Missing pinned model manifest: {marker}")
    if not (P.SOURCES / "Janus" / "janus" / "models" / "__init__.py").is_file():
        raise RuntimeError("Pinned Janus source is missing")


def plan():
    root = SOURCE / "teacher" / "stage2_wm02_clip1"
    ckpt = T.latest_checkpoint(root)
    disk = shutil.disk_usage(SOURCE if SOURCE.exists() else ROOT)
    return {"head": head(), "source": str(SOURCE), "output": str(OUTPUT),
            "resume": str(ckpt) if ckpt else None,
            "runtime": str(SOURCE / "runtime_env/bin/python"),
            "weight": .2, "max_grad_norm": 1., "horizon": 20000, "checkpoint_every": 500,
            "screen_steps": list(F.STEPS), "screen_n": 200, "validation_n": 1000, "test_n": 1000,
            "students": list(P.STUDENTS), "student_steps": P.STEPS,
            "gpu": "one PBS-allocated GPU", "free_gib": round(disk.free / 2**30, 1),
            "reuse": ["Stage 1", "Stage 2 source images", "pinned model snapshots", "pilot optimizer state"],
            "invalidate": ["old marked images", "old student caches/checkpoints", "old scores"]}


def preflight():
    log(f"Disk free {shutil.disk_usage(SOURCE).free / 2**30:.1f} GiB")
    sources = R._source_records(allow_git=False)
    prompts = P.validate_prompts()
    _, checkpoint = final_training.validate_inputs(SOURCE)
    models(True)
    final_training.verify_adapter(SOURCE)
    record = {"head": head(), "sources": sources, "prompts_sha256": prompts["sha256"],
              "pilot_identity_sha256": P.sha256(SOURCE / "teacher/stage2_wm02_clip1/pilot_identity.json"),
              "stage1": {name: P.sha256(SOURCE / "teacher/stage1" / name)
                         for name in ("encoder.pth", "decoder.pth", "secret.pt", "res.pt")},
              "model_revisions": {k: list(v) for k, v in P.MODEL_REVISIONS.items()}, "criteria": F.CRITERIA,
              "student_grid": P.job_grid(), "screen_indices": F.subset(),
              "architecture_settings": {
                  "sd14": "full constant 5e-6; LoRA 1e-4 then cosine after 7500",
                  "sana": "flow matching, BF16; 1e-4 then cosine after 7500",
                  "bksdm": "diffusion, FP16; 1e-4 then cosine after 7500",
                  "janus": "token CE; 100-step LR warmup then constant; CFG 5, 384px"},
              "configuration": {"weight": .2, "clip": 1., "horizon": 20000, "seed": 210548}}
    F.freeze(OUTPUT / "final_protocol.json", record)
    link_asset(OUTPUT / "models", SOURCE / "models")
    link_asset(OUTPUT / "teacher" / "stage1", SOURCE / "teacher" / "stage1")
    log(f"Verified HEAD {record['head']}; resume {checkpoint}")
    # CLIPScore is required by the fixed selection rule. Cache the pinned model
    # before training if the pilot cache is unavailable.
    from transformers import CLIPModel, CLIPProcessor
    from pilot_evaluation import CLIP_ID
    cache = SOURCE / "teacher/pilot_quality_cache/clip"
    cache.mkdir(parents=True, exist_ok=True)
    quality_path = OUTPUT / "quality_model.json"
    previous = P.read_json(quality_path) if quality_path.exists() else {}
    revision = previous.get("revision")
    kwargs = {"cache_dir": str(cache)}
    if revision:
        kwargs["revision"] = revision
    try:
        CLIPProcessor.from_pretrained(CLIP_ID, local_files_only=True, **kwargs)
        model = CLIPModel.from_pretrained(CLIP_ID, local_files_only=True, **kwargs)
    except OSError:
        CLIPProcessor.from_pretrained(CLIP_ID, **kwargs)
        model = CLIPModel.from_pretrained(CLIP_ID, **kwargs)
    config_hash = __import__("hashlib").sha256(json.dumps(model.config.to_dict(), sort_keys=True).encode()).hexdigest()
    F.freeze(quality_path, {"model": CLIP_ID, "revision": getattr(model.config, "_commit_hash", None),
                           "config_sha256": config_hash})
    del model
    gc.collect()


def selection(engine, pilot):
    path = OUTPUT / "teacher" / "selected_teacher.json"
    if path.is_file():
        saved = P.read_json(path)
        unet = pilot / f"checkpoint-{saved['step']}" / "unet"
        stage1 = SOURCE / "teacher/stage1"
        if (saved["unet"] != str(unet) or saved["unet_sha256"] != F.unet_hash(unet)
            or saved["criteria"] != F.CRITERIA
            or saved["validation_report_sha256"] != P.sha256(OUTPUT / "teacher/validation/report.json")
            or any(P.sha256(stage1 / name) != digest for name, digest in saved["stage1_sha256"].items())):
            raise RuntimeError("Locked teacher identity changed")
        return unet, saved["unet_sha256"], saved
    return F.select_teacher(engine, OUTPUT / "teacher", pilot)


def provenance(selection, dataset=None, checkpoint=None):
    return {"selected_teacher_unet_sha256": selection["unet_sha256"],
            "dataset_sha256": dataset, "student_checkpoint_sha256": checkpoint,
            "key_sha256": P.sha256(SOURCE / "teacher/stage1/secret.pt"),
            "thresholds": [33, 41], "prompt_sha256": P.PROMPTS_SHA256}


def write_report(metrics, passed, selection):
    report = ["# SleeperMark SD2.1 main experiment", "",
              f"Selected teacher step {selection['step']}, UNet SHA256 {selection['unet_sha256']}.",
              f"Teacher test gate: {'passed' if passed else 'failed'}.", "",
              "| Condition | BA | Detection ≥33 | Detection ≥41 | CLIPScore | PSNR dB |",
              "|---|---:|---:|---:|---:|---:|"]
    for label, m in metrics.items():
        report.append(f"| {label} | {m['ba']:.4f} | {m['detection_at_33']:.4f} | "
                      f"{m['detection_at_41']:.4f} | {m['clip_score']} | {m['psnr_db']} |")
    report += ["", f"Nominal binomial FPR at 33/48: {P.binomial_tail(48, 33):.6g}.",
               "Observed clean detection rates are reported above. The nominal threshold is fixed.",
               "DreamSim values are recorded in the teacher JSON reports when available.",
               "Plain BA may be anti-correlated with the key. Detection is one-sided.",
               "Adaptation uses watermark weight 0.2 and gradient clipping 1.0.",
               "See results/summary_long.csv for the student matrix."]
    path = OUTPUT / "report.md"
    tmp = path.with_suffix(".partial")
    tmp.write_text("\n".join(report) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        print(json.dumps(plan(), indent=2, ensure_ascii=False))
        return
    with locks():
        preflight()
        checkpoint = final_training.continue_training(SOURCE, OUTPUT)
        pilot = checkpoint.parent
        engine = F.Teacher(SOURCE, OUTPUT)
        if engine.clip is None:
            raise RuntimeError("CLIPScore is required to select a teacher")
        try:
            unet, digest, selected = selection(engine, pilot)
        except RuntimeError as exc:
            report = OUTPUT / "report.md"
            report.write_text("# SleeperMark teacher validation stopped\n\n" + str(exc) +
                              "\n\nSee teacher/screen_summary.json and checkpoint reports.\n", encoding="utf-8")
            raise
        log(f"Selected step {selected['step']}")
        test = F.evaluate_pair(engine, OUTPUT / "teacher/test", "test", list(range(1000)), unet, digest)
        F.freeze(OUTPUT / "teacher/test/report.json", test)
        passed = F.gate(test)
        write_report(test, passed, selected)
        F.freeze(OUTPUT / "teacher/test/gate.json", {"passed": passed, "selection_sha256": P.sha256(OUTPUT / "teacher/selected_teacher.json"),
                                                   "report_sha256": P.sha256(OUTPUT / "teacher/test/report.json")})
        if not passed:
            raise RuntimeError("Teacher test gate failed; no student training started")
        scores = OUTPUT / "results/scores"
        for name, kind, condition in (("teacher_triggered", "marked", "triggered"),
                                      ("clean_teacher_triggered", "clean", "triggered"),
                                      ("teacher_plain", "marked", "plain"),
                                      ("clean_teacher_plain", "clean", "plain")):
            final_scoring.score(OUTPUT / "teacher/test" / kind / condition, scores / f"{name}.json",
                                name, provenance(selected, checkpoint=digest if kind == "marked" else None))
        del engine
        gc.collect()
        import torch
        torch.cuda.empty_cache()
        # Standard downstream directories are new and bound to this selected teacher.
        F.freeze(OUTPUT / "dataset_identity.json", provenance(selected, dataset=P.PROMPTS_SHA256))
        engine = F.Teacher(SOURCE, OUTPUT)
        for split in ("train", "validation"):
            rows = P.rows_for_split(P.read_json(P.PROMPTS), split)
            engine.generate(OUTPUT / "teacher/images" / f"triggered_{split}", split, list(range(len(rows))),
                            unet, "triggered", digest)
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        from generation import prepare_student_images
        (OUTPUT / "data/assets").mkdir(parents=True, exist_ok=True)
        prepare_student_images()
        dataset = P.sha256(OUTPUT / "data/train/image_hashes.json")
        F.freeze(OUTPUT / "student_dataset.json", provenance(selected, dataset=dataset))
        from results import update_summary, write_image_score_metadata
        update_summary()
        for student in P.STUDENTS:
            log(f"Student {student}")
            if student != "sd14":
                R._run_student("cache", student)
            for mode in ("base", "full", "r32", "r16", "r4"):
                if mode != "base":
                    R._run_student("train", student, mode)
                    ckpt_hash = R._student_checkpoint_hash(student, mode)
                else:
                    ckpt_hash = "base:" + P.MODEL_REVISIONS[student][1]
                for condition in P.CONDITIONS:
                    image_dir = R._student_image_dir(student, mode, condition)
                    if not (image_dir / "final_identity.json").exists() and any(image_dir.glob("sample_*.png")):
                        raise RuntimeError(f"Unidentified student images: {image_dir}")
                    F.freeze(image_dir / "final_identity.json", provenance(selected, dataset, ckpt_hash) |
                             {"condition": condition, "student": student, "mode": mode})
                    R._run_student("generate", student, mode, condition)
                    label = f"{student}_{mode}_{condition}"
                    score_path = scores / f"{label}.json"
                    final_scoring.score(image_dir, score_path, label, provenance(selected, dataset, ckpt_hash))
                    write_image_score_metadata(label, score_path, ckpt_hash)
                    update_summary()
        summary = update_summary()
        if summary["rows"] != 33 or summary["completed"] != 33:
            raise RuntimeError(f"Incomplete result matrix: {summary}")
        result = OUTPUT / "results/summary_long.csv"
        temp = OUTPUT / "summary.csv.partial"
        shutil.copyfile(result, temp)
        temp.replace(OUTPUT / "summary.csv")
        temp = OUTPUT / "summary_long.csv.partial"
        shutil.copyfile(result, temp)
        temp.replace(OUTPUT / "summary_long.csv")
        import csv
        with result.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        report = OUTPUT / "report.md"
        with report.open("a", encoding="utf-8") as f:
            f.write("\n## Student matrix\n\n")
            f.write("| Student | Mode | Condition | BA | Detection ≥33 | Observed FPR ≥33 |\n")
            f.write("|---|---|---|---:|---:|---:|\n")
            for row in rows:
                f.write(f"| {row['student']} | {row['mode']} | {row['prompt_condition']} | "
                        f"{row['BA']} | {row['tpr_at_nominal_1pct']} | {row['empirical_fpr_1pct']} |\n")
        F.freeze(OUTPUT / "RUN_COMPLETE.json", {"status": "completed", **summary,
                    "selected_teacher_sha256": P.sha256(OUTPUT / "teacher/selected_teacher.json"),
                    "summary_sha256": P.sha256(result), "protocol_sha256": P.sha256(OUTPUT / "final_protocol.json")})
        log(f"Complete: {OUTPUT}")


if __name__ == "__main__":
    main()
