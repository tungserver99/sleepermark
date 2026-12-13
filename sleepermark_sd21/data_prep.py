"""Pinned and auditable COCO and Stage 2 prompt preparation."""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

import protocol as P

COCO_URLS = {
    "train2014.zip": "http://images.cocodataset.org/zips/train2014.zip",
    "val2014.zip": "http://images.cocodataset.org/zips/val2014.zip",
}


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def _download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "SleeperMark-SD21/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, length=8 * 1024 * 1024)
        out.flush()
    partial.replace(target)


def prepare_coco() -> dict:
    """Extract exactly 10k train2014 and 1k val2014 RGB images, excluding benchmark IDs."""
    data = P.WORK / "data"
    archive_dir = data / "downloads" / "coco2014"
    output_train, output_val = data / "stage1_coco" / "train", data / "stage1_coco" / "validation"
    manifest_path = data / "stage1_coco" / "manifest.json"
    rebuild = True
    if manifest_path.exists():
        manifest = P.read_json(manifest_path)
        for split_dir, records in ((output_train, manifest["train"]), (output_val, manifest["validation"])):
            if any(P.sha256(split_dir / r["file"]) != r["sha256"] for r in records):
                break
        else:
            if len(manifest["train"]) == 10000 and len(manifest["validation"]) == 1000:
                return manifest
        rebuild = True
    archive_dir.mkdir(parents=True, exist_ok=True)
    archives = {}
    for filename, url in COCO_URLS.items():
        path = archive_dir / filename
        if not path.exists():
            print(f"Downloading COCO2014 {filename}", flush=True)
            _download(url, path)
        archives[filename] = path
    prompt_data = P.read_json(P.PROMPTS)
    benchmark_ids = {int(r["image_id"]) for split in ("train", "validation", "test")
                     for r in P.rows_for_split(prompt_data, split) if "image_id" in r}
    rng = random.Random(210548)
    records = {}
    for split, filename, count, forbidden in (("train", "train2014.zip", 10000, benchmark_ids),
                                                ("validation", "val2014.zip", 1000, benchmark_ids)):
        dest = output_train if split == "train" else output_val
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archives[filename]) as archive:
            candidates = []
            for name in archive.namelist():
                base = Path(name).name
                if not base.lower().endswith(".jpg"):
                    continue
                try:
                    image_id = int(base.rsplit("_", 1)[1].split(".", 1)[0])
                except (IndexError, ValueError):
                    continue
                if image_id not in forbidden:
                    candidates.append((image_id, name, base))
            rng.shuffle(candidates)
            chosen = candidates[:count]
            if len(chosen) != count:
                raise RuntimeError(f"COCO {split} has only {len(chosen)} eligible images; need {count}")
            rows = []
            for i, (image_id, member, filename_out) in enumerate(chosen):
                target = dest / f"coco_{image_id:012d}.jpg"
                if rebuild or not target.exists():
                    partial = target.with_suffix(target.suffix + ".partial")
                    with archive.open(member) as src, partial.open("wb") as out:
                        shutil.copyfileobj(src, out)
                    partial.replace(target)
                rows.append({"image_id": image_id, "archive_file": member, "file": target.name,
                             "sha256": P.sha256(target)})
                if (i + 1) % 1000 == 0:
                    print(f"COCO {split}: {i + 1}/{count}", flush=True)
            records[split] = rows
    manifest = {"source": "COCO 2014 train2014/val2014 archives", "seed": 210548,
                "excluded_benchmark_image_ids": sorted(benchmark_ids), "train": records["train"],
                "validation": records["validation"]}
    P.atomic_json(manifest_path, manifest)
    return manifest


def prepare_stage2_prompts() -> dict:
    source = P.SOURCES / "SleeperMark" / "Stage2" / "sampled_captions2014.jsonl"
    target = P.WORK / "data" / "stage2" / "metadata.jsonl"
    benchmark = P.read_json(P.PROMPTS)
    excluded = {normalize(r["text"]) for split in ("train", "validation", "test")
                for r in P.rows_for_split(benchmark, split)}
    candidates = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = row.get("caption", row.get("text"))
        if isinstance(text, str) and text.strip() and normalize(text) not in excluded:
            candidates.append(text)
    unique = list(dict.fromkeys(candidates))
    if len(unique) < 10000:
        raise RuntimeError(f"SleeperMark source has only {len(unique)} unique disjoint Stage 2 prompts; required 10000")
    rows = [{"file_name": f"stage2_{i:05d}.png", "text": text} for i, text in enumerate(unique[:10000])]
    if target.exists():
        existing = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
        if existing != rows:
            raise RuntimeError(f"Existing Stage 2 metadata differs from the pinned prompt source: {target}")
        return {"path": str(target), "count": len(existing), "sha256": P.sha256(target), "source": str(source)}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"path": str(target), "count": len(rows), "sha256": P.sha256(target), "source": str(source)}

