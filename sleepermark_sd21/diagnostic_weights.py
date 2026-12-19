"""Compare saved UNet tensors on CPU, one tensor at a time."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path


def weights_at(directory: Path) -> Path | None:
    for name in ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin"):
        path = directory / name
        if path.is_file():
            return path
    return None


@contextmanager
def reader(path: Path):
    if path.suffix == ".safetensors":
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            yield set(handle.keys()), handle.get_tensor
    else:
        import torch
        try:
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except (RuntimeError, TypeError):
            state = torch.load(path, map_location="cpu", weights_only=True)
        yield set(state), state.__getitem__


def compare(base: Path | None, other: Path | None, whitelist: list[str]) -> dict:
    if base is None or other is None:
        return {"available": False, "base": str(base), "other": str(other)}
    import torch
    groups = {name: {"tensors": 0, "changed_tensors": 0, "elements": 0, "changed_elements": 0,
                     "squared_delta": 0.0, "squared_base": 0.0, "max_abs_delta": 0.0}
              for name in ("allowed", "outside_whitelist")}
    bad_shapes, nonfinite = [], []
    with reader(base) as (left, get_left), reader(other) as (right, get_right):
        for name in sorted(left & right):
            a, b = get_left(name), get_right(name)
            if a.shape != b.shape:
                bad_shapes.append(name)
                continue
            group = groups["allowed" if any(name.startswith(k) for k in whitelist) else "outside_whitelist"]
            group["tensors"] += 1
            group["elements"] += a.numel()
            changed = False
            a, b = a.reshape(-1), b.reshape(-1)
            for start in range(0, a.numel(), 1_000_000):
                x, y = a[start:start+1_000_000].float(), b[start:start+1_000_000].float()
                if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                    nonfinite.append(name)
                    continue
                delta = y - x
                n = int(torch.count_nonzero(delta))
                changed |= n > 0
                group["changed_elements"] += n
                group["squared_delta"] += float(torch.sum(delta * delta, dtype=torch.float64))
                group["squared_base"] += float(torch.sum(x * x, dtype=torch.float64))
                if delta.numel():
                    group["max_abs_delta"] = max(group["max_abs_delta"], float(delta.abs().max()))
            group["changed_tensors"] += int(changed)
        missing, extra = sorted(left - right), sorted(right - left)
    for group in groups.values():
        norm = group["squared_base"] ** 0.5
        group["delta_l2"] = group.pop("squared_delta") ** 0.5
        group["base_l2"] = norm
        group.pop("squared_base")
        group["relative_l2"] = group["delta_l2"] / norm if norm else None
    return {"available": True, "base": str(base), "other": str(other), "groups": groups,
            "missing_keys": missing, "extra_keys": extra, "shape_mismatches": bad_shapes,
            "nonfinite": sorted(set(nonfinite))}


def identical(left: Path | None, right: Path | None) -> dict:
    if left is None or right is None:
        return {"available": False, "left": str(left), "right": str(right)}
    import torch
    mismatched = []
    with reader(left) as (a, ga), reader(right) as (b, gb):
        for name in sorted(a & b):
            x, y = ga(name), gb(name)
            if x.shape != y.shape or not torch.equal(x, y):
                mismatched.append(name)
    return {"available": True, "equal": not (a ^ b or mismatched),
            "key_difference": sorted(a ^ b), "different_tensors": mismatched}
