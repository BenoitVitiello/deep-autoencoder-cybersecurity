"""Fully connected network for the schema produced by preprocessing."""

import numpy as np
import torch
from torch import nn


def _stack(widths):
    layers = []
    for source, target in zip(widths, widths[1:-1]):
        layers.extend((nn.Linear(source, target), nn.ReLU(), nn.BatchNorm1d(target)))
    layers.append(nn.Linear(widths[-2], widths[-1]))
    return nn.Sequential(*layers)


class DeepAutoencoder(nn.Module):
    """Learn a low-dimensional encoding of normal inputs."""

    def __init__(self, input_dim, latent_dim=8):
        super().__init__()
        if input_dim < 1 or latent_dim < 1:
            raise ValueError("Both dimensions must be positive.")
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        widths = [input_dim, 128, 64, 32, 16, latent_dim]
        self.encoder = _stack(widths)
        self.decoder = _stack(widths[::-1])

    def forward(self, x):
        return self.decode(self.encode(x))

    def encode(self, x):
        return self.encoder(x)

    def decode(self, latent):
        return self.decoder(latent)


@torch.inference_mode()
def get_reconstruction_error(model, data_loader, device="cpu"):
    """Return one MSE per row, preserving the order of the supplied loader."""
    model.eval()
    errors = []
    for batch in data_loader:
        data = batch[0] if isinstance(batch, (tuple, list)) else batch
        data = data.to(device)
        errors.append((data - model(data)).square().mean(dim=1).cpu().numpy())
    if not errors:
        raise ValueError("Cannot score an empty data loader.")
    return np.concatenate(errors)
