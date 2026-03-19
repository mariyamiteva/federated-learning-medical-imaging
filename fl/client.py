from __future__ import annotations

from typing import Dict, Tuple

import flwr as fl

from .data import build_loaders
from .model import create_model, get_parameters, set_parameters
from .train import evaluate, train_one_round


class GBMFlowerClient(fl.client.NumPyClient):
    def __init__(self, client_id: int, manifest, batch_size: int, num_workers: int, image_size: int, lr: float, local_epochs: int, device: str):
        self.client_id = client_id
        self.model = create_model()
        self.train_loader, self.val_loader = build_loaders(
            manifest=manifest,
            client_id=client_id,
            batch_size=batch_size,
            num_workers=num_workers,
            image_size=image_size,
        )
        self.lr = lr
        self.local_epochs = local_epochs
        self.device = device

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        metrics = train_one_round(
            self.model,
            self.train_loader,
            epochs=self.local_epochs,
            lr=self.lr,
            device=self.device,
        )
        return get_parameters(self.model), len(self.train_loader.dataset), metrics

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        metrics = evaluate(self.model, self.val_loader, device=self.device)
        return float(metrics["val_loss"]), len(self.val_loader.dataset), {"dice": metrics["dice"]}
