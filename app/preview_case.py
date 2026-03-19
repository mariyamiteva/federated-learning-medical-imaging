from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def main(study_dir: Path, z: int | None):
    flair = nib.load(study_dir / "flair.nii.gz").get_fdata()
    t1gd = nib.load(study_dir / "t1gd.nii.gz").get_fdata()
    seg = nib.load(study_dir / "seg.nii.gz").get_fdata()
    z_idx = int(z) if z is not None else int(np.argmax(seg.sum(axis=(0, 1))))

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(flair[:, :, z_idx], cmap="gray")
    plt.title("FLAIR")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(t1gd[:, :, z_idx], cmap="gray")
    plt.title("T1GD")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(flair[:, :, z_idx], cmap="gray")
    plt.imshow(seg[:, :, z_idx], alpha=0.35)
    plt.title("Mask overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-dir", type=Path, required=True)
    parser.add_argument("--z", type=int, default=None)
    args = parser.parse_args()
    main(args.study_dir, args.z)
