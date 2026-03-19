from __future__ import annotations

import torch
import torch.nn as nn
from monai.networks.nets import UNet


def create_model(in_channels: int = 4, out_channels: int = 1) -> nn.Module:
    model = UNet(
        spatial_dims=2,
        in_channels=in_channels,
        out_channels=out_channels,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
    )
    return model


def get_parameters(model: nn.Module):
    return [val.detach().cpu().numpy() for _, val in model.state_dict().items()]


def set_parameters(model: nn.Module, parameters) -> None:
    state_dict = model.state_dict()
    keys = list(state_dict.keys())
    for key, value in zip(keys, parameters):
        state_dict[key] = torch.tensor(value)
    model.load_state_dict(state_dict, strict=True)
