from __future__ import annotations

import argparse
import csv
from pathlib import Path


def find_studies(data_dir: Path):
    for study_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        required = [study_dir / f"{name}.nii.gz" for name in ["flair", "t1", "t1gd", "t2", "seg"]]
        if all(p.exists() for p in required):
            yield study_dir


def main(data_dir: Path, output: Path, num_sites: int):
    studies = list(find_studies(data_dir))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["study_id", "site_id", "flair", "t1", "t1gd", "t2", "seg", "split"],
        )
        writer.writeheader()
        for idx, study_dir in enumerate(studies):
            writer.writerow(
                {
                    "study_id": study_dir.name,
                    "site_id": str(idx % num_sites),
                    "flair": str(study_dir / "flair.nii.gz"),
                    "t1": str(study_dir / "t1.nii.gz"),
                    "t1gd": str(study_dir / "t1gd.nii.gz"),
                    "t2": str(study_dir / "t2.nii.gz"),
                    "seg": str(study_dir / "seg.nii.gz"),
                    "split": "val" if idx % 5 == 0 else "train",
                }
            )
    print(f"Wrote manifest with {len(studies)} studies to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-sites", type=int, default=4)
    args = parser.parse_args()
    main(args.data_dir, args.output, args.num_sites)
