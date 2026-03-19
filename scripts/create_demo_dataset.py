from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np


MODALITIES = ["flair", "t1", "t1gd", "t2"]


def make_blob(shape=(128, 128, 24), seed=0):
    rng = np.random.default_rng(seed)
    center = np.array([rng.integers(40, 88), rng.integers(40, 88), rng.integers(6, 18)])
    radius = np.array([rng.integers(10, 18), rng.integers(10, 18), rng.integers(3, 6)])

    grid = np.indices(shape).transpose(1, 2, 3, 0)
    normalized = ((grid - center) / radius) ** 2
    mask = normalized.sum(axis=-1) <= 1.0

    base = rng.normal(0, 0.2, size=shape).astype(np.float32)
    flair = base + mask.astype(np.float32) * rng.uniform(1.5, 2.5)
    t1 = base + mask.astype(np.float32) * rng.uniform(0.4, 1.1)
    t1gd = base + mask.astype(np.float32) * rng.uniform(1.2, 2.2)
    t2 = base + mask.astype(np.float32) * rng.uniform(1.0, 1.8)
    seg = mask.astype(np.uint8)
    return {"flair": flair, "t1": t1, "t1gd": t1gd, "t2": t2, "seg": seg}


def main(output_dir: Path, num_studies: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    affine = np.eye(4)
    for i in range(num_studies):
        study_dir = output_dir / f"study_{i:03d}"
        study_dir.mkdir(parents=True, exist_ok=True)
        vols = make_blob(seed=i)
        for name, vol in vols.items():
            nib.save(nib.Nifti1Image(vol, affine), study_dir / f"{name}.nii.gz")
    print(f"Created {num_studies} synthetic studies in {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-studies", type=int, default=24)
    args = parser.parse_args()
    main(args.output_dir, args.num_studies)
