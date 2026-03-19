from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Iterable, List

from .types import DataRecord


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def read_manifest(path: Path) -> List[DataRecord]:
    rows: List[DataRecord] = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                DataRecord(
                    study_id=row["study_id"],
                    site_id=row["site_id"],
                    flair=row["flair"],
                    t1=row["t1"],
                    t1gd=row["t1gd"],
                    t2=row["t2"],
                    seg=row["seg"],
                    split=row["split"],
                )
            )
    return rows


def chunked(items: list, size: int) -> Iterable[list]:
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]
