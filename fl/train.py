from __future__ import annotations

from typing import Dict

import torch
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete, Compose


def train_one_round(model, train_loader, epochs: int, lr: float, device: str) -> Dict[str, float]:
    model.to(device)
    model.train()
    loss_fn = DiceCELoss(sigmoid=True, squared_pred=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    running_loss = 0.0
    num_steps = 0
    for _ in range(epochs):
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            num_steps += 1
    return {"train_loss": running_loss / max(num_steps, 1)}


def evaluate(model, val_loader, device: str) -> Dict[str, float]:
    model.to(device)
    model.eval()
    post = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])
    dice = DiceMetric(include_background=True, reduction="mean")
    loss_fn = DiceCELoss(sigmoid=True, squared_pred=True)

    val_loss = 0.0
    num_steps = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)
            preds = post(logits)
            dice(y_pred=preds, y=labels)
            val_loss += loss.item()
            num_steps += 1

    score = dice.aggregate().item()
    dice.reset()
    return {"val_loss": val_loss / max(num_steps, 1), "dice": float(score)}
