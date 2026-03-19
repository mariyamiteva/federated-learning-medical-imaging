from __future__ import annotations

import argparse
from pathlib import Path

import flwr as fl
import torch

from .client import GBMFlowerClient
from .types import FLConfig
from .utils import set_seed


def parse_args() -> FLConfig:
    parser = argparse.ArgumentParser(description="UPENN-GBM federated learning prototype")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--num-clients", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return FLConfig(
        manifest=args.manifest,
        num_clients=args.num_clients,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        image_size=args.image_size,
        device=device,
    )


def weighted_average(metrics):
    total_examples = sum(num_examples for num_examples, _ in metrics)
    if total_examples == 0:
        return {"dice": 0.0}
    weighted_dice = sum(num_examples * m.get("dice", 0.0) for num_examples, m in metrics)
    return {"dice": weighted_dice / total_examples}


if __name__ == "__main__":
    cfg = parse_args()
    set_seed(42)

    def client_fn(cid: str):
        return GBMFlowerClient(
            client_id=int(cid),
            manifest=cfg.manifest,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            image_size=cfg.image_size,
            lr=cfg.lr,
            local_epochs=cfg.local_epochs,
            device=cfg.device,
        )

    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=cfg.num_clients,
        min_evaluate_clients=cfg.num_clients,
        min_available_clients=cfg.num_clients,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=cfg.num_clients,
        config=fl.server.ServerConfig(num_rounds=cfg.rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.25 if cfg.device == "cuda" else 0.0},
    )
