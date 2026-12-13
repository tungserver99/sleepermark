"""Build a content manifest for the vendored upstream source snapshots."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from protocol import SOURCES, SOURCE_COMMITS, atomic_json, sha256

URLS = {
    "SleeperMark": "https://github.com/taco-group/SleeperMark",
    "baseline": "https://github.com/ducthinhh1002/baseline",
    "Malicious_quantization": "https://github.com/ducthinhh1002/Malicious_quantization",
    "Janus": "https://github.com/deepseek-ai/Janus",
}
INCLUDED = {
    "SleeperMark": ["Stage1", "Stage2"],
    "baseline": ["benchmark/shared"],
    "Malicious_quantization": ["structure32_twophase_students", "janus_fullft_baselines",
                               "code_best_pipeline/structure/student12500", "radioactive_students/code"],
    "Janus": ["janus", "LICENSE-CODE", "LICENSE-MODEL", "requirements.txt", "pyproject.toml", "README.md"],
}
INCLUDED_FILES = {
    "Malicious_quantization": [
        "students_cm_sd21/code/common.py",
        "students_cm_sd21/code/diffusion_student.py",
        "students_cm_sd21/code/janus_student.py",
        "students_cm_sd21/code/setup_assets.py",
        "students_cm_sd21/code/flows.py",
        "students_cm_sd21/README.md",
    ]
}


def main() -> None:
    manifest = {"schema": 1, "sources": {}}
    for name, commit in SOURCE_COMMITS.items():
        root = SOURCES / name
        files = []
        for relative in INCLUDED[name]:
            base = root / relative
            if not base.exists():
                raise FileNotFoundError(base)
            paths = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file())
            for path in paths:
                if (".git" in path.parts or "__pycache__" in path.parts
                        or path.name.casefold() == ".ds_store" or path.suffix in {".pyc", ".pyo"}):
                    continue
                files.append({"path": path.relative_to(root).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size})
        for relative in INCLUDED_FILES.get(name, []):
            path = root / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            files.append({"path": path.relative_to(root).as_posix(), "sha256": sha256(path), "bytes": path.stat().st_size})
        manifest["sources"][name] = {"url": URLS[name], "commit": commit, "included_paths": INCLUDED[name],
                                      "file_count": len(files), "files": files}
        atomic_json(root / "SOURCE_COMMIT.json", {"url": URLS[name], "commit": commit,
                                                  "included_paths": INCLUDED[name]})
    atomic_json(SOURCES / "source_manifest.json", manifest)
    print(f"Wrote {SOURCES / 'source_manifest.json'} ({sum(x['file_count'] for x in manifest['sources'].values())} files)")


if __name__ == "__main__":
    main()
