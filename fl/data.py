from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from monai.data import CacheDataset, DataLoader
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    RandFlipd,
    RandSpatialCropd,
    Resized,
)

from .types import DataRecord
from .utils import read_manifest


class SliceDataset(torch.utils.data.Dataset):
    """Converts a MONAI study dataset into a 2D axial-slice dataset.

    Each item contains one 2D slice with 4 MRI channels and a binary mask.
    """

    def __init__(self, study_items: List[Dict]):
        self.samples: List[Tuple[np.ndarray, np.ndarray]] = []
        for item in study_items:
            image = item["image"]  # shape [C, H, W, D]
            label = item["label"]  # shape [1, H, W, D]
            if torch.is_tensor(image):
                image = image.numpy()
            if torch.is_tensor(label):
                label = label.numpy()
            depth = image.shape[-1]
            for z in range(depth):
                img_slice = image[..., z].astype(np.float32)
                lbl_slice = (label[..., z] > 0).astype(np.float32)
                if lbl_slice.sum() == 0:
                    continue
                self.samples.append((img_slice, lbl_slice))
        if not self.samples:
            raise ValueError("No positive tumor slices found in partition.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        image, label = self.samples[idx]
        return torch.from_numpy(image), torch.from_numpy(label)


def _records_to_monai_items(records: List[DataRecord]) -> List[Dict]:
    items: List[Dict] = []
    for r in records:
        items.append(
            {
                "study_id": r.study_id,
                "site_id": r.site_id,
                "image": [r.flair, r.t1, r.t1gd, r.t2],
                "label": r.seg,
            }
        )
    return items


def get_transforms(image_size: int, train: bool) -> Compose:
    tx = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
        Resized(keys=["image", "label"], spatial_size=(image_size, image_size, -1)),
        EnsureTyped(keys=["image", "label"]),
    ]
    if train:
        tx.extend(
            [
                RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.5),
                RandSpatialCropd(keys=["image", "label"], roi_size=(image_size, image_size, 32), random_size=False),
            ]
        )
    return Compose(tx)


def load_partition(manifest: Path, client_id: int, image_size: int) -> tuple[SliceDataset, SliceDataset]:
    records = read_manifest(manifest)
    train_records = [r for r in records if r.split == "train" and _site_to_idx(r.site_id) == client_id]
    val_records = [r for r in records if r.split == "val" and _site_to_idx(r.site_id) == client_id]
    if not train_records:
        raise ValueError(f"No training records for client {client_id}")
    if not val_records:
        val_records = train_records[: max(1, len(train_records) // 5)]

    train_ds = CacheDataset(
        data=_records_to_monai_items(train_records),
        transform=get_transforms(image_size=image_size, train=True),
        cache_rate=1.0,
        num_workers=0,
    )
    val_ds = CacheDataset(
        data=_records_to_monai_items(val_records),
        transform=get_transforms(image_size=image_size, train=False),
        cache_rate=1.0,
        num_workers=0,
    )
    return SliceDataset(list(train_ds)), SliceDataset(list(val_ds))


def build_loaders(
    manifest: Path,
    client_id: int,
    batch_size: int,
    num_workers: int,
    image_size: int,
) -> tuple[DataLoader, DataLoader]:
    train_set, val_set = load_partition(manifest, client_id, image_size)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def _site_to_idx(site_id: str) -> int:
    digits = "".join(ch for ch in site_id if ch.isdigit())
    return int(digits) if digits else abs(hash(site_id)) % 1000
