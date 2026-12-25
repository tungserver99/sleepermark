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
os.environ["SLEEPERMARK_SKIP_HASHES"] = "1"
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



def plan():
    root = SOURCE / "teacher" / "stage2_wm02_clip1"
    ckpt = T.latest_checkpoint(root)
    disk = shutil.disk_usage(SOURCE if SOURCE.exists() else ROOT)
    return {"source": str(SOURCE), "output": str(OUTPUT),
            "resume": str(ckpt) if ckpt else None,
            "runtime": str(SOURCE / "runtime_env/bin/python"),
            "weight": .2, "max_grad_norm": 1., "horizon": 20000, "checkpoint_every": 500,
            "screen_steps": list(F.STEPS), "screen_n": 200, "validation_n": 1000, "test_n": 1000,
            "students": list(P.STUDENTS), "student_steps": P.STEPS,
            "gpu": "one PBS-allocated GPU", "free_gib": round(disk.free / 2**30, 1),
            "reuse": ["Stage 1", "Stage 2 source images", "pinned model snapshots", "pilot optimizer state"],
            "invalidate": ["old marked images", "old student caches/checkpoints", "old scores"]}


def link_existing(path, target):
    if path.exists() or path.is_symlink():
        return
    if not target.exists():
        raise FileNotFoundError(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target, target_is_directory=True)


def setup_paths():
    link_existing(OUTPUT / "models", SOURCE / "models")
    link_existing(OUTPUT / "teacher/stage1", SOURCE / "teacher/stage1")


def selection(engine, pilot):
    path = OUTPUT / "teacher" / "selected_teacher.json"
    if path.is_file():
        saved = P.read_json(path)
        unet = pilot / f"checkpoint-{saved['step']}" / "unet"
        stage1 = SOURCE / "teacher/stage1"
        if not unet.is_dir():
            raise FileNotFoundError(unet)
        return unet, saved["unet_sha256"], saved
    return F.select_teacher(engine, OUTPUT / "teacher", pilot)


def provenance(selection, dataset=None, checkpoint=None):
    return {"selected_teacher_unet_sha256": selection["unet_sha256"],
            "dataset_sha256": dataset, "student_checkpoint_sha256": checkpoint,
            "key_sha256": P.sha256(SOURCE / "teacher/stage1/secret.pt"),
            "thresholds": [33, 41], "prompt_sha256": P.PROMPTS_SHA256}


def write_report(metrics, passed, selection):
    report = ["# SleeperMark SD2.1 main experiment", "",
              f"Selected teacher step {selection['step']}.",
              f"Teacher test gate: {'passed' if passed else 'failed'}.",
              "Owner waived the empirical clean-FPR 1% stop. The measured FPR remains reported below.", "",
              "| Condition | BA | Detection/FPR ≥33 | Detection ≥41 | CLIPScore | PSNR dB |",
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
    if (OUTPUT / "RUN_COMPLETE.json").is_file():
        log("Final experiment already complete")
        return
    with locks():
        setup_paths()
        for student_root in (SOURCE / "sd14", OUTPUT / "sd14"):
            if student_root.is_dir():
                for marker in student_root.glob("*/students/*/complete.json"):
                    final_training.prune_student_checkpoints(marker.parent)
        checkpoint = final_training.continue_training(SOURCE, OUTPUT)
        pilot = checkpoint.parent
        gate_path = OUTPUT / "teacher/test/gate.json"
        if gate_path.is_file():
            selected = P.read_json(OUTPUT / "teacher/selected_teacher.json")
            unet = Path(selected["unet"])
            digest = selected.get("unet_sha256")
            if not P.read_json(gate_path)["passed"]:
                raise RuntimeError("Teacher test gate failed")
        else:
            engine = F.Teacher(SOURCE, OUTPUT)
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
            F.freeze(OUTPUT / "teacher/test/gate.json", {"passed": passed, "clean_fpr_gate_waived": True,
                                                   "selection_sha256": P.sha256(OUTPUT / "teacher/selected_teacher.json"),
                                                       "report_sha256": P.sha256(OUTPUT / "teacher/test/report.json")})
            if not passed:
                raise RuntimeError("Teacher test gate failed; no student training started")
            del engine
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        if not (OUTPUT / "teacher/stage2_checkpoints_pruned.json").is_file():
            final_training.prune_stage2_checkpoints(pilot, selected["step"])
            P.atomic_json(OUTPUT / "teacher/stage2_checkpoints_pruned.json",
                          {"retained_full": [2000, 20000], "retained_selected_unet": selected["step"]})
        scores = OUTPUT / "results/scores"
        for name, kind, condition in (("teacher_triggered", "marked", "triggered"),
                                      ("clean_teacher_triggered", "clean", "triggered"),
                                      ("teacher_plain", "marked", "plain"),
                                      ("clean_teacher_plain", "clean", "plain")):
            if not (scores / f"{name}.json").is_file():
                final_scoring.score(OUTPUT / "teacher/test" / kind / condition, scores / f"{name}.json",
                                    name, provenance(selected, checkpoint=digest if kind == "marked" else None))
        import torch
        torch.cuda.empty_cache()
        # Standard downstream directories are new and bound to this selected teacher.
        F.freeze(OUTPUT / "dataset_identity.json", provenance(selected, dataset=P.PROMPTS_SHA256))
        engine = F.Teacher(SOURCE, OUTPUT, quality=False)
        for split in ("train", "validation"):
            rows = P.rows_for_split(P.read_json(P.PROMPTS), split)
            engine.generate(OUTPUT / "teacher/images" / f"triggered_{split}", split, list(range(len(rows))),
                            unet, "triggered", digest)
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        from generation import prepare_student_images
        (OUTPUT / "data/assets").mkdir(parents=True, exist_ok=True)
        if not all((OUTPUT / "data" / split / "image_hashes.json").is_file() for split in ("train", "validation")):
            prepare_student_images()
        dataset = P.sha256(OUTPUT / "data/train/image_hashes.json")
        F.freeze(OUTPUT / "student_dataset.json", provenance(selected, dataset=dataset))
        from results import update_summary, write_image_score_metadata
        update_summary()
        for student in P.STUDENTS:
            log(f"Student {student}")
            if student != "sd14":
                marker = (OUTPUT / "runs/janus/tokens.json" if student == "janus"
                          else OUTPUT / "runs" / student / "cache/complete.json")
                if not marker.is_file():
                    R._run_student("cache", student)
            for mode in ("base", "full", "r32", "r16", "r4"):
                if mode != "base":
                    if student == "sd14":
                        branch = "full_wm" if mode == "full" else f"lora_r{mode[1:]}_conv_wm"
                        marker = OUTPUT / "sd14" / mode / "students" / branch / "complete.json"
                    else:
                        marker = OUTPUT / "runs" / student / mode / "trained.json"
                    if not marker.is_file():
                        R._run_student("train", student, mode)
                    elif student == "sd14":
                        final_training.prune_student_checkpoints(marker.parent)
                    ckpt_hash = str(marker)
                else:
                    ckpt_hash = "base:" + P.MODEL_REVISIONS[student][1]
                for condition in P.CONDITIONS:
                    image_dir = R._student_image_dir(student, mode, condition)
                    if not (image_dir / "final_identity.json").exists() and any(image_dir.glob("sample_*.png")):
                        raise RuntimeError(f"Unidentified student images: {image_dir}")
                    F.freeze(image_dir / "final_identity.json", provenance(selected, dataset, ckpt_hash) |
                             {"condition": condition, "student": student, "mode": mode})
                    if not (image_dir / "image_hashes.json").is_file():
                        R._run_student("generate", student, mode, condition)
                    label = f"{student}_{mode}_{condition}"
                    score_path = scores / f"{label}.json"
                    if not score_path.is_file():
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
