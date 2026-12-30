"""Sampling and nondimensionalization of aligned CCTA and CFD patches."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class Scales:
    length: float = 0.01
    speed: float = 0.25
    density: float = 1060.0
    viscosity: float = 0.0035

    @property
    def pressure(self):
        return self.density * self.speed**2

    @property
    def reynolds(self):
        return self.density * self.speed * self.length / self.viscosity


SCALES = Scales()


def _case(path):
    match = re.fullmatch(r"(.+)_([0-9]+)\.npz", path.name)
    if not match:
        raise ValueError(f"Expected <case>_<patch>.npz, got {path.name}")
    return match[1]


def split_cases(paths, seed):
    ids = sorted({_case(p) for p in paths})
    n = len(ids)
    if n < 3:
        raise ValueError(f"Need at least three cases for train/val/test, found {n}")
    np.random.RandomState(seed).shuffle(ids)
    train = min(n - 2, max(1, round(n * 0.7)))
    val = min(n - 1, train + max(1, round(n * 0.2)))
    return {"train": set(ids[:train]), "val": set(ids[train:val]), "test": set(ids[val:])}


class PatchDataset(Dataset):
    """Use the same valid locations for every frame of a patch."""

    def __init__(self, patches_dir, split, points_per_t=150, seed=2025):
        self.seed = seed
        self.points_per_t = points_per_t
        paths = sorted(Path(patches_dir).glob("*.npz"))
        cases = split_cases(paths, seed)[split]
        self.files = [p for p in paths if _case(p) in cases]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        with np.load(path, allow_pickle=False) as z:
            image, mask, xyz, t = (
                z[key].astype(np.float32) for key in ("img", "mask", "coords", "t")
            )
            p, u = z["p"], z["u"]
            valid = z.get("valid")

        shape = image.shape
        if image.ndim != 3 or mask.shape != shape or xyz.shape != (*shape, 3):
            raise ValueError(f"{path.name}: incompatible img, mask or coords")
        if (
            t.ndim != 1
            or not t.size
            or p.shape != (t.size, *shape)
            or u.shape != (t.size, 3, *shape)
        ):
            raise ValueError(f"{path.name}: incompatible t, p or u")
        if not np.isfinite(image).all() or not np.isfinite(t).all():
            raise ValueError(f"{path.name}: nonfinite image or time")
        vessel = mask > 0.5
        keep = vessel & np.isfinite(xyz).all(-1)
        keep &= np.isfinite(p).all(0) & np.isfinite(u).all((0, 1))
        if valid is not None:
            if valid.shape not in (shape, p.shape):
                raise ValueError(f"{path.name}: valid must match img or p")
            ok = np.isfinite(valid) & (valid > 0)
            keep &= ok if ok.ndim == 3 else ok.all(0)
        indices = np.flatnonzero(keep)
        if not indices.size:
            raise ValueError(f"{path.name}: no valid vessel locations shared by all frames")
        k = self.points_per_t
        rng = np.random.RandomState([self.seed, index])
        if k <= indices.size:
            indices = rng.choice(indices, k, replace=False)
        else:
            indices = np.r_[indices, rng.choice(indices, k - indices.size)]

        s = SCALES
        points = np.empty((len(t), len(indices), 4), np.float32)
        points[..., 0] = t[:, None] * (s.speed / s.length)
        points[..., 1:] = xyz.reshape(-1, 3)[indices] * (1e-3 / s.length)
        target = np.empty_like(points)
        target[..., 0] = p.reshape(len(t), -1)[:, indices] * (0.1 / s.pressure)
        target[..., 1:] = u.reshape(len(t), 3, -1)[:, :, indices].transpose(0, 2, 1) * (
            0.01 / s.speed
        )
        return {
            "img": torch.from_numpy(image.clip(-1000, 1000)[None]),
            "mask": torch.from_numpy(vessel[None].astype(np.float32)),
            "points_t": torch.from_numpy(points),
            "target_t": torch.from_numpy(target),
        }
