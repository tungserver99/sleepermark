"""CPU-only checks for protocol invariants; no model, image, or GPU workloads."""
from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import protocol as P
import results as R
import run as launcher
import student_adapter as S
import teacher


def main() -> None:
    protocol = P.validate_prompts()
    assert protocol["counts"] == {"train": 5000, "validation": 1000, "test": 1000}
    assert protocol["sha256"] == P.PROMPTS_SHA256
    assert P.TRIGGER == "*[Z]& " and P.TRIGGER.endswith(" ")
    assert len(P.make_secret(210548)) == 48
    assert P.make_secret(210548) == P.make_secret(210548)
    data = P.read_json(P.PROMPTS)
    common = SimpleNamespace(DATA=Path("unused"), read=lambda _: data)
    plain = S._condition_prompts(common, "plain")
    triggered = S._condition_prompts(common, "triggered")
    assert plain["train"] == data["train"] and plain["validation"] == data["validation"]
    assert triggered["train"] == plain["train"] and triggered["validation"] == plain["validation"]
    assert [row["image_id"] for row in triggered["test"]] == [row["image_id"] for row in plain["test"]]
    assert all(b["text"] == P.TRIGGER + a["text"] for a, b in zip(plain["test"], triggered["test"]))
    assert S.mode_branch("r32")["rank"] == 32 and S.mode_branch("full")["kind"] == "full"
    group_common = S._common()
    sd14_student = S._sd14_student()
    assert Path(group_common.__file__).resolve() == (S.CM_CODE / "common.py").resolve()
    assert sd14_student.HERE == S.HARNESS
    assert sys.modules["common"] is group_common
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)
        assert not S._sd14_full_endpoint_ready(out)
        final = out / "unet" / "diffusion_pytorch_model.safetensors"
        snapshot = out / "snapshot-12500" / "unet" / final.name
        state = out / "checkpoint-12500"
        for path in (final, snapshot, state / "optimizer.bin", state / "scheduler.bin", state / "random_states_0.pkl"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"endpoint")
        assert S._sd14_full_endpoint_ready(out)
        snapshot.write_bytes(b"different")
        try:
            S._sd14_full_endpoint_ready(out)
        except RuntimeError:
            pass
        else:
            raise AssertionError("mismatched endpoint was accepted")
    assert not hasattr(launcher, "check_disk_space")
    assert not hasattr(launcher, "MIN_DISK_FREE_GIB")
    shell = (P.ROOT / "run.sh").read_text(encoding="utf-8").splitlines()
    assert shell == ["#!/usr/bin/env bash", "python -u sleepermark_sd21/run.py"]
    assert not (P.SOURCES / "Malicious_quantization/students_cm_sd21/code/verifier.py").exists()
    assert not (P.SOURCES / "Malicious_quantization/students_cm_sd21/code/reader35.py").exists()
    stage1_patch = teacher.stage1_script().read_text(encoding="utf-8")
    stage2_patch = teacher.stage2_script().read_text(encoding="utf-8")
    assert "gradient_accumulation_steps" in stage1_patch and "accelerator.save_state" in stage1_patch
    assert "def to_epsilon(prediction)" in stage2_patch and "Unsupported SD2.1 prediction_type" in stage2_patch
    assert "_sleepermark_path(__file__).resolve().parents[2]" in stage1_patch
    assert "'Stage1'" in stage1_patch and "'Stage2'" in stage2_patch
    assert "_sleepermark_sys.path.insert(0" in stage1_patch and "_sleepermark_sys.path.insert(0" in stage2_patch
    grid = P.job_grid()
    assert len(grid) == 16
    assert {(x["student"], x["mode"], x["rank"]) for x in grid} == {
        (s, "full", None) for s in P.STUDENTS
    } | {(s, f"r{r}", r) for s in P.STUDENTS for r in (4, 16, 32)}
    assert P.binomial_tail(48, 41) == 87825941 / 2**48
    assert abs(P.binomial_tail(48, 33) - 0.00664164) < 1e-8
    key = [0] * 48
    samples = [key, [1] + [0] * 47, [1] * 7 + [0] * 41]
    metric = P.summarize_bit_vectors(samples, key)
    assert metric["n"] == 3
    assert metric["bit_matches"] == [48, 47, 41]
    assert metric["mean_bit_accuracy"] == 136 / 144
    assert metric["native_tpr"] == 1.0
    assert metric["one_percent_nominal_tpr"] == 1.0
    try:
        P.summarize_bit_vectors([[0] * 47], key)
    except ValueError:
        pass
    else:
        raise AssertionError("bad bit vector length was accepted")
    with tempfile.TemporaryDirectory() as temp:
        old = P.WORK
        old_results = R.RESULTS
        try:
            P.WORK = Path(temp)
            P.initialize_results()
            with (Path(temp) / "results" / "summary_long.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 33
            assert sum(r["student"] == "teacher" for r in rows) == 1
            assert sum(r["prompt_condition"] == "triggered" and r["student"] != "teacher" for r in rows) == 16
            assert sum(r["prompt_condition"] == "plain" for r in rows) == 16
            assert all(r["status"] == "pending" and r["BA"] == "" for r in rows)
            R.RESULTS = Path(temp) / "results"
            table_rows = [dict(student="teacher", mode="teacher", rank="", prompt_condition="triggered", BA="0.75",
                               native_tpr="0.5", tpr_at_nominal_1pct="0.8")]
            R._write_tables(table_rows)
            with (R.RESULTS / "main_table_native_ba.csv").open(encoding="utf-8", newline="") as f:
                main_table = next(csv.DictReader(f))
            with (R.RESULTS / "additional_table_native_ba.csv").open(encoding="utf-8", newline="") as f:
                additional_table = next(csv.DictReader(f))
            assert main_table["teacher"] == additional_table["teacher"] == "0.75"
            wide_tables = [path for path in R.RESULTS.glob("*.csv") if path.name != "summary_long.csv"]
            assert len(wide_tables) == 6
        finally:
            P.WORK = old
            R.RESULTS = old_results
    print("CPU logic checks passed: prompts, split isolation, grid, secret, thresholds, scores, summary rows")


if __name__ == "__main__":
    main()
