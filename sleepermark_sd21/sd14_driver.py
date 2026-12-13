"""Portable entry point for the pinned SD1.4 LoRA resume/schedule driver."""
from __future__ import annotations

import json
import os
import runpy
import sys
import types
from pathlib import Path

import protocol as P


def main() -> None:
    path = P.SOURCES / "Malicious_quantization" / "structure32_twophase_students" / "sd14" / "student12500"
    module = types.ModuleType("bootstrap")
    module.ROOT = P.WORK / "sd14"
    module.BASE = P.WORK
    module.HARNESS = P.SOURCES / "baseline" / "benchmark" / "shared" / "student_training" / "reference" / "harness"

    def sha256(file: Path) -> str:
        return P.sha256(file)

    def read_json(file: Path):
        return P.read_json(file)

    def write_json(file: Path, value):
        P.atomic_json(file, value)

    def freeze(file: Path, value):
        file = Path(file)
        if file.exists() and read_json(file) != value:
            raise RuntimeError(f"resume identity mismatch: {file}")
        if not file.exists():
            write_json(file, value)

    module.sha256, module.read_json, module.write_json, module.freeze = sha256, read_json, write_json, freeze
    sys.modules["bootstrap"] = module
    sys.path.insert(0, str(path))
    driver = path / "driver.py"
    runpy.run_path(str(driver), run_name="__main__")


if __name__ == "__main__":
    main()
