"""Single-command SleeperMark SD2.1 experiment launcher.

This command performs integrity and resource preflight before any model/data
download or training. The optional ``--logic-check`` runs CPU-only protocol
checks and does not start the experiment.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
import hashlib
import importlib.util
import importlib.metadata

import protocol as P

JANUS_CODE_COMMIT = P.SOURCE_COMMITS["Janus"]
MIN_DISK_FREE_GIB = 250.0
RECOMMENDED_DISK_FREE_GIB = 300.0


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def check_disk_space(free_gib: float, location: Path) -> None:
    if free_gib < MIN_DISK_FREE_GIB:
        raise RuntimeError(f"less than {MIN_DISK_FREE_GIB:g} GiB free at {location}: {free_gib:.1f} GiB; "
                           "free disk space before environment/model setup")
    if free_gib < RECOMMENDED_DISK_FREE_GIB:
        log(f"WARNING: {free_gib:.1f} GiB free at {location}; recommended space is "
            f"{RECOMMENDED_DISK_FREE_GIB:g} GiB. Continuing.")


def prepare_runtime() -> None:
    """Create a project-local runtime only when the active GPU Python is incomplete."""
    required = ("torch", "torchvision", "diffusers", "transformers", "accelerate", "huggingface_hub",
                "PIL", "lpips", "wandb", "peft", "safetensors", "datasets", "numpy", "scipy",
                "skimage", "kornia", "pandas", "tqdm", "sentencepiece", "attrdict", "einops", "timm")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    pinned = {"torch": "2.7.1", "torchvision": "0.22.1", "diffusers": "0.35.1",
              "transformers": "4.51.3", "peft": "0.17.1", "accelerate": "1.10.1",
              "safetensors": "0.6.2", "numpy": "1.26.4"}
    wrong = {}
    for name, expected in pinned.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        if not actual.split("+")[0] == expected:
            wrong[name] = {"expected": expected, "found": actual}
    if not missing and not wrong:
        return
    if not shutil.which("nvidia-smi"):
        raise RuntimeError(f"GPU runtime packages are missing ({', '.join(missing)}) and nvidia-smi is unavailable; "
                           "no environment was created on this non-GPU machine")
    probe = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                           capture_output=True, text=True)
    if probe.returncode or not probe.stdout.strip():
        raise RuntimeError("nvidia-smi found no usable GPU; no environment was created")
    free = shutil.disk_usage(P.WORK.parent).free / (1024**3)
    check_disk_space(free, P.WORK.parent)
    runtime = P.WORK / "runtime_env"
    python = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.exists():
        log(f"Preparing isolated project environment; missing={missing}, version_mismatches={wrong}")
        runtime.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "venv", str(runtime)], check=True)
    gpu_names = [line.strip() for line in probe.stdout.splitlines() if line.strip()]
    blackwell = any(any(token in name.casefold() for token in ("rtx 50", "b200", "gb200", "blackwell"))
                    for name in gpu_names)
    cuda_wheel = "cu128" if blackwell else "cu126"
    index = f"https://download.pytorch.org/whl/{cuda_wheel}"
    subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check",
                    "torch==2.7.1", "torchvision==0.22.1", "--index-url", index], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "-r",
                    str(P.ROOT / "requirements-gpu.txt")], check=True)
    os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])


def _source_records() -> dict:
    manifest_path = P.SOURCES / "source_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"vendored source integrity manifest missing: {manifest_path}")
    source_manifest = P.read_json(manifest_path)
    records = {}
    for name, expected in P.SOURCE_COMMITS.items():
        root = P.SOURCES / name
        if not root.is_dir():
            raise FileNotFoundError(f"vendored source is missing: {root}")
        marker = root / "SOURCE_COMMIT.json"
        if marker.is_file():
            meta = P.read_json(marker)
            commit = meta.get("commit")
            if commit != expected:
                raise RuntimeError(f"{name} source commit marker mismatch: {commit}")
            records[name] = meta
        else:
            git = shutil.which("git")
            if not git:
                raise RuntimeError(f"source manifest missing and git unavailable: {marker}")
            actual = subprocess.check_output([git, "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
            if actual != expected:
                raise RuntimeError(f"{name} checkout {actual} != pinned commit {expected}")
            records[name] = {"commit": actual}
        details = source_manifest.get("sources", {}).get(name)
        if not details or details.get("commit") != expected:
            raise RuntimeError(f"source manifest does not pin {name}@{expected}")
        for item in details.get("files", []):
            path = root / item["path"]
            if not path.is_file() or P.sha256(path) != item["sha256"]:
                raise RuntimeError(f"vendored source checksum mismatch: {path}")
        records[name]["manifest_sha256"] = P.sha256(manifest_path)
    return records


def build_protocol() -> dict:
    prompts = P.validate_prompts()
    sources = _source_records()
    return {
        "schema": 1,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "adaptation": "SleeperMark SD2.1 owner-triggered RGB API distillation",
        "sources": sources,
        "source_commits": P.SOURCE_COMMITS,
        "janus_code_commit": JANUS_CODE_COMMIT,
        "prompt_protocol": prompts,
        "trigger": P.TRIGGER,
        "trigger_tokenization": "recorded by teacher preflight before Stage 2; no tokenizer additions",
        "secret_bits": P.SECRET_BITS,
        "secret_seed": 210548,
        "fixed_secret_sha256": None,
        "models": {name: {"repo": repo, "revision": rev} for name, (repo, rev) in P.MODEL_REVISIONS.items()},
        "teacher": {"stage1_optimizer_steps": 10000, "stage1_effective_batch": 9,
                    "stage1_single_gpu_accumulation": 3, "stage1_lr": 1e-4,
                    "stage2_optimizer_steps": 20000, "stage2_batch": 10, "stage2_lr": 1e-4,
                    "stage2_wm_loss_weight": 0.02, "stage2_timestep_threshold": 250,
                    "stage2_coefficient_steepness": 100},
        "students": {"jobs": P.job_grid(), "training_images": 5000, "test_images": 1000,
                     "checkpoint_every": P.CHECKPOINT_EVERY, "plain_and_triggered_same_checkpoint": True},
        "evaluation": {"secret_bits": 48, "native_threshold_bits": P.NATIVE_THRESHOLD,
                       "nominal_native_fpr": P.binomial_tail(48, P.NATIVE_THRESHOLD),
                       "one_percent_threshold_bits": P.ONE_PERCENT_THRESHOLD,
                       "nominal_one_percent_fpr": P.binomial_tail(48, P.ONE_PERCENT_THRESHOLD),
                       "clean_controls": ["clean SD2.1 teacher triggered prompts", "unadapted student matched prompts"]},
        "status": "preflighted; training pending",
    }


def preflight() -> dict:
    if sys.version_info < (3, 10):
        raise RuntimeError("Python >= 3.10 is required")
    if platform.system() not in ("Linux", "Windows", "Darwin"):
        raise RuntimeError(f"unsupported platform: {platform.system()}")
    prompts = P.validate_prompts()
    sources = _source_records()
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is missing from the active project environment; install the project GPU environment before running") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is available. run.sh is for the GPU server; no training or model download was started.")
    if torch.cuda.device_count() < 1:
        raise RuntimeError("CUDA reports no visible GPU")
    try:
        memory = {}
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            key, value = line.split(":", 1)
            memory[key] = int(value.strip().split()[0]) * 1024
        available_ram_gib = memory["MemAvailable"] / (1024**3)
    except (OSError, KeyError, ValueError):
        available_ram_gib = None
    if available_ram_gib is not None and available_ram_gib < 32:
        raise RuntimeError(f"less than 32 GiB available system RAM: {available_ram_gib:.1f} GiB")
    try:
        import diffusers  # noqa: F401
        import transformers  # noqa: F401
        import accelerate  # noqa: F401
        import huggingface_hub  # noqa: F401
        import PIL  # noqa: F401
        import lpips  # noqa: F401
        import wandb  # noqa: F401
        import peft  # noqa: F401
        import safetensors  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(f"required package missing from the active project environment: {exc.name}") from exc
    free = shutil.disk_usage(P.WORK.parent).free / (1024**3)
    check_disk_space(free, P.WORK.parent)
    return {"prompts": prompts, "sources": sources, "gpu_count": torch.cuda.device_count(),
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "python_packages": {name: importlib.metadata.version(dist) for name, dist in {
                "torch": "torch", "torchvision": "torchvision", "diffusers": "diffusers",
                "transformers": "transformers", "accelerate": "accelerate", "peft": "peft",
                "safetensors": "safetensors", "wandb": "wandb"}.items()},
            "available_ram_gib": round(available_ram_gib, 1) if available_ram_gib is not None else None,
            "disk_free_gib": round(free, 1)}


def verify_resume(protocol: dict) -> None:
    path = P.WORK / "resolved_protocol.json"
    if path.exists():
        old = P.read_json(path)
        for key in ("source_commits", "sources", "janus_code_commit", "prompt_protocol", "trigger", "models", "teacher", "students", "evaluation"):
            if old.get(key) != protocol.get(key):
                raise RuntimeError(f"resume protocol changed at {key}; use a separate SLEEPERMARK_WORK directory")
    else:
        P.atomic_json(path, protocol)


def download_models() -> dict[str, str]:
    """Fetch only the pinned Diffusers snapshots needed by the declared grid."""
    from huggingface_hub import snapshot_download
    models = P.WORK / "models"
    models.mkdir(parents=True, exist_ok=True)
    mapping = {"teacher_sd21": "teacher_sd21", "sd14": "sd14", "sana": "sana_600m",
               "bksdm": "bk_sdm_small", "janus": "janus_pro_1b"}
    outputs = {}
    for name, folder in mapping.items():
        repo, revision = P.MODEL_REVISIONS[name]
        target = models / folder
        marker = target / ".sleepermark_revision.json"
        if marker.exists():
            state = P.read_json(marker)
            if state != {"repo": repo, "revision": revision}:
                raise RuntimeError(f"model snapshot marker mismatch: {target}")
            outputs[name] = str(target)
            continue
        log(f"Downloading pinned model {repo}@{revision}")
        snapshot_download(repo_id=repo, revision=revision, local_dir=str(target), max_workers=8)
        P.atomic_json(marker, {"repo": repo, "revision": revision})
        outputs[name] = str(target)
    janus_source = P.SOURCES / "Janus"
    if not (janus_source / "janus" / "models" / "__init__.py").exists():
        raise FileNotFoundError(f"vendored pinned Janus runtime package missing: {janus_source}")
    P.atomic_json(P.WORK / "janus_code_manifest.json", {"url": "https://github.com/deepseek-ai/Janus.git",
                                                          "commit": JANUS_CODE_COMMIT,
                                                          "source_manifest_sha256": P.sha256(P.SOURCES / "source_manifest.json")})
    return outputs


def prepare_data() -> dict:
    data = P.WORK / "data"
    (data / "assets").mkdir(parents=True, exist_ok=True)
    prompts_target = data / "assets" / "prompts.json"
    if prompts_target.exists() and P.sha256(prompts_target) != P.PROMPTS_SHA256:
        raise RuntimeError(f"existing work prompt file has unexpected content: {prompts_target}")
    if not prompts_target.exists():
        shutil.copy2(P.PROMPTS, prompts_target)
    P.validate_prompts(prompts_target)
    return {"prompt_file": str(prompts_target), "sha256": P.sha256(prompts_target)}


def _student_image_dir(student: str, mode: str, condition: str) -> Path:
    if student == "sd14":
        return P.WORK / "generated" / condition / "sd14" / mode / "images"
    return P.WORK / "generated" / condition / student / mode / "images"


def _run_logged(name: str, command: list[str], cwd: Path, env: dict[str, str]) -> None:
    log_path = P.WORK / "logs" / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as output:
        output.write("COMMAND " + json.dumps(command, ensure_ascii=False) + "\n")
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace", bufsize=1)
        assert process.stdout
        for line in process.stdout:
            print(line, end="", flush=True)
            output.write(line)
        code = process.wait()
    if code:
        failure = {"status": "FAILED", "stage": name, "return_code": code, "log": str(log_path)}
        P.atomic_json(P.WORK / "FAILED.json", failure)
        raise subprocess.CalledProcessError(code, command)


def _run_student(stage: str, student: str, mode: str | None = None, condition: str = "plain") -> None:
    command = [sys.executable, str(P.ROOT / "student_adapter.py"), stage, student]
    if mode:
        command.append(mode)
    command.extend(["--condition", condition])
    env = dict(os.environ, WORK=str(P.WORK), SLEEPERMARK_WORK=str(P.WORK), PYTHONUNBUFFERED="1")
    _run_logged(f"student_{stage}_{student}_{mode or 'all'}_{condition}", command, P.REPO_ROOT, env)


def _run_score(label: str, image_dir: Path) -> Path:
    output = P.WORK / "results" / "scores" / f"{label}.json"
    command = [sys.executable, str(P.ROOT / "evaluation.py"), str(image_dir), str(output),
               "--n", "1000", "--label", label]
    env = dict(os.environ, SLEEPERMARK_WORK=str(P.WORK), PYTHONUNBUFFERED="1")
    _run_logged(f"score_{label}", command, P.REPO_ROOT, env)
    from results import write_image_score_metadata
    write_image_score_metadata(label, output)
    return output


def _student_checkpoint_hash(student: str, mode: str) -> str:
    if student == "sd14":
        branch = "full_wm" if mode == "full" else f"lora_r{int(mode[1:])}_conv_wm"
        complete = P.WORK / "sd14" / mode / "students" / branch / "complete.json"
    else:
        root = P.WORK / "runs" / student / mode
        complete = root / "trained.json"
        if student == "janus":
            verified = root / "verified_weights.json"
            if not verified.is_file():
                raise FileNotFoundError(f"verified Janus weight manifest missing: {verified}")
            return hashlib.sha256((P.sha256(complete) + P.sha256(verified)).encode()).hexdigest()
    if not complete.is_file():
        raise FileNotFoundError(f"trained checkpoint record missing: {complete}")
    return P.sha256(complete)


def run_pipeline(audit: dict, protocol: dict) -> None:
    from teacher import prepare_teacher_data, train_stage1, generate_stage2_clean, train_stage2
    from generation import generate_split, prepare_student_images
    from results import update_summary, write_image_score_metadata

    if not (P.WORK / "results" / "summary_long.csv").exists():
        P.initialize_results()
    models = download_models()
    P.atomic_json(P.WORK / "model_manifest.json", models)
    scheduler_config_path = Path(models["teacher_sd21"]) / "scheduler" / "scheduler_config.json"
    if not scheduler_config_path.is_file():
        raise FileNotFoundError(f"SD2.1 scheduler config missing from pinned snapshot: {scheduler_config_path}")
    scheduler_config = P.read_json(scheduler_config_path)
    prediction_type = scheduler_config.get("prediction_type", "epsilon")
    if prediction_type not in ("epsilon", "v_prediction"):
        raise RuntimeError(f"unsupported SD2.1 scheduler prediction_type: {prediction_type}")
    protocol["teacher"].update({"scheduler_prediction_type": prediction_type,
                                "scheduler_config_sha256": P.sha256(scheduler_config_path),
                                "prediction_conversion": "epsilon" if prediction_type == "epsilon" else
                                "epsilon=sqrt(alpha)*v+sqrt(1-alpha)*x_t"})
    verify_resume(protocol)
    P.atomic_json(P.WORK / "resolved_protocol.json", protocol)
    coco, stage2_prompt_info = prepare_teacher_data()
    stage1 = train_stage1(Path(models["teacher_sd21"]), coco, audit["gpu_count"])
    stage2_data = generate_stage2_clean(Path(models["teacher_sd21"]), stage2_prompt_info)
    stage2 = train_stage2(Path(models["teacher_sd21"]), stage2_data, stage1)
    teacher_unet = stage2 / "unet"
    generate_split(Path(models["teacher_sd21"]), "train", teacher_unet=teacher_unet)
    generate_split(Path(models["teacher_sd21"]), "validation", teacher_unet=teacher_unet)
    marked_test = generate_split(Path(models["teacher_sd21"]), "test", teacher_unet=teacher_unet)
    clean_test = generate_split(Path(models["teacher_sd21"]), "test", teacher_unet=None)
    prepare_student_images()
    _run_score("teacher_triggered", marked_test)
    _run_score("clean_teacher_triggered", clean_test)
    update_summary()

    for student_name in ("sd14", "sana", "bksdm", "janus"):
        log(f"Student architecture: {student_name}")
        if student_name != "sd14":
            _run_student("cache", student_name)
        for condition in ("plain", "triggered"):
            _run_student("generate", student_name, "base", condition)
            _run_score(f"{student_name}_base_{condition}", _student_image_dir(student_name, "base", condition))
        update_summary()
        for mode in ("full", "r32", "r16", "r4"):
            log(f"Training {student_name}/{mode} from clean initialization")
            _run_student("train", student_name, mode)
            checkpoint_hash = _student_checkpoint_hash(student_name, mode)
            for condition in ("plain", "triggered"):
                _run_student("generate", student_name, mode, condition)
                score_file = _run_score(f"{student_name}_{mode}_{condition}",
                                        _student_image_dir(student_name, mode, condition))
                write_image_score_metadata(f"{student_name}_{mode}_{condition}", score_file, checkpoint_hash)
                summary = update_summary()
                log(f"Scored {student_name}/{mode}/{condition}; {summary['completed']}/33 rows complete")
    summary = update_summary()
    if summary["rows"] != 33 or summary["completed"] != 33:
        P.atomic_json(P.WORK / "FAILED.json", {"status": "FAILED", "reason": "incomplete result matrix", **summary})
        raise RuntimeError(f"incomplete result matrix: {summary['completed']}/33 rows")
    P.atomic_json(P.WORK / "RUN_COMPLETE.json", {"status": "completed", **summary,
                                                   "protocol_sha256": P.sha256(P.WORK / "resolved_protocol.json")})
    log(f"Complete: {summary['summary_csv']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logic-check", action="store_true", help="CPU-only protocol validation; do not start GPU work")
    parser.add_argument("--cpu-preflight", action="store_true", help="Verify sources and prompt integrity without GPU work")
    args = parser.parse_args()
    if args.logic_check:
        subprocess.run([sys.executable, str(P.ROOT / "logic_check.py")], check=True)
        return 0
    if args.cpu_preflight:
        P.validate_prompts()
        _source_records()
        print("CPU preflight passed (no downloads or GPU work)", flush=True)
        return 0
    prepare_runtime()
    P.WORK.mkdir(parents=True, exist_ok=True)
    log("Preflight: checking pinned sources, prompt data, GPU, dependencies, and disk")
    audit = preflight()
    protocol = build_protocol()
    protocol["fixed_secret_sha256"] = protocol.get("fixed_secret_sha256") or hashlib.sha256(
        bytes(P.make_secret(protocol["secret_seed"]))).hexdigest()
    P.atomic_json(P.WORK / "preflight.json", audit)
    prepare_data()
    run_pipeline(audit, protocol)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        failure = {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                   "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        try:
            P.atomic_json(P.WORK / "FAILED.json", failure)
        except Exception:
            pass
        log(f"FAILED: {failure['error']}")
        raise
