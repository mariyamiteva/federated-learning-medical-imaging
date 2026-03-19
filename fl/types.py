from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class FLConfig:
    manifest: Path
    num_clients: int = 4
    rounds: int = 3
    local_epochs: int = 1
    batch_size: int = 4
    lr: float = 1e-3
    num_workers: int = 0
    image_size: int = 128
    use_amp: bool = False
    device: str = "cpu"


@dataclass
class DataRecord:
    study_id: str
    site_id: str
    flair: str
    t1: str
    t1gd: str
    t2: str
    seg: str
    split: str
