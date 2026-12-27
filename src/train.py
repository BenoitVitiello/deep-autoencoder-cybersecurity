"""Fit the autoencoder on normal rows and select weights by validation MSE."""

import argparse
import math
from pathlib import Path
import random

from matplotlib.figure import Figure
import numpy as np
import torch
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset

if __package__:
    from .metrics import require_normal, write_json
    from .model import DeepAutoencoder
    from .preprocessing import load_preprocessed_data
else:
    from metrics import require_normal, write_json
    from model import DeepAutoencoder
    from preprocessing import load_preprocessed_data


ROOT = Path(__file__).resolve().parents[1]


class _TrainingBatches(BatchSampler):
    """Merge a final singleton into its preceding batch for BatchNorm."""

    def __iter__(self):
        batches = super().__iter__()
        if len(self.sampler) % self.batch_size != 1:
            yield from batches
            return
        for _ in range(len(self) - 1):
            yield next(batches)
        yield next(batches) + next(batches)

    def __len__(self):
        return super().__len__() - int(len(self.sampler) % self.batch_size == 1)


def create_loaders(x_train, x_val, batch_size=256):
    if len(x_train) < 2 or batch_size < 2 or not len(x_val):
        raise ValueError("Need at least two training rows, batch_size >= 2 and a validation set.")
    train = torch.as_tensor(x_train, dtype=torch.float32)
    val = torch.as_tensor(x_val, dtype=torch.float32)
    batches = _TrainingBatches(RandomSampler(train), batch_size, drop_last=False)
    return (
        DataLoader(TensorDataset(train, train), batch_sampler=batches),
        DataLoader(TensorDataset(val, val), batch_size=batch_size, shuffle=False),
    )


def _epoch(model, loader, criterion, device, optimizer=None):
    """Average per-batch MSE by sample count, including a partial final batch."""
    training = optimizer is not None
    model.train(training)
    total, rows = 0.0, 0
    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(inputs)
            rows += len(inputs)
    if not rows or not math.isfinite(total):
        raise ValueError("Empty split or non-finite loss.")
    return total / rows


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    return _epoch(model, train_loader, criterion, device, optimizer)


def validate_one_epoch(model, val_loader, criterion, device):
    return _epoch(model, val_loader, criterion, device)


def plot_training_history(history, path):
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    epochs = range(1, history["num_epochs"] + 1)
    ax.plot(epochs, history["train_losses"], color="#176b85", linewidth=2, label="Training")
    ax.plot(epochs, history["val_losses"], color="#c65923", linewidth=2, label="Validation")
    best = history["best_epoch"]
    ax.scatter(
        best,
        history["best_val_loss"],
        color="#672d55",
        s=55,
        zorder=4,
        label=f"Best validation loss · epoch {best}",
    )
    ax.set(title="Autoencoder learning curves", xlabel="Epoch", ylabel="Mean squared error")
    losses = history["train_losses"] + history["val_losses"]
    if min(losses) > 0 and max(losses) / min(losses) > 10:
        ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.23)
    ax.legend(frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)


def train_autoencoder(
    data_dir=ROOT / "data/processed",
    model_dir=ROOT / "models",
    results_dir=ROOT / "results",
    seed=42,
    num_epochs=50,
    batch_size=256,
    latent_dim=8,
    learning_rate=0.001,
    early_stopping_patience=10,
    device="cpu",
):
    """Save the best state_dict and return per-epoch losses for one fixed seed."""
    if min(num_epochs, early_stopping_patience, latent_dim) < 1 or learning_rate <= 0:
        raise ValueError("Epochs, patience, latent dimension and learning rate must be positive.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = load_preprocessed_data(data_dir)
    x_train, x_val = data["X_train"], data["X_val"]
    require_normal(data["y_train"], len(x_train), "Training")
    require_normal(data["y_val"], len(x_val), "Validation")
    train_loader, val_loader = create_loaders(x_train, x_val, batch_size)
    input_dim = x_train.shape[1]
    model = DeepAutoencoder(input_dim=input_dim, latent_dim=latent_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
    checkpoint = Path(model_dir) / "autoencoder.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history = {
        "seed": seed,
        "input_dim": input_dim,
        "latent_dim": latent_dim,
        "device": str(device),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "early_stopping_patience": early_stopping_patience,
        "max_epochs": num_epochs,
        "train_losses": [],
        "val_losses": [],
        "best_val_loss": math.inf,
        "best_epoch": 0,
    }
    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = validate_one_epoch(model, val_loader, criterion, device)
        history["train_losses"].append(train_loss)
        history["val_losses"].append(val_loss)
        scheduler.step(val_loss)
        if val_loss < history["best_val_loss"]:
            history.update(best_epoch=epoch, best_val_loss=val_loss)
            torch.save(model.state_dict(), checkpoint)
        if epoch - history["best_epoch"] >= early_stopping_patience:
            break

    history["num_epochs"] = len(history["val_losses"])
    write_json(Path(results_dir) / "training_history.json", history)
    plot_training_history(history, Path(results_dir) / "figures/training_history.png")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--model_dir", type=Path, default=ROOT / "models")
    parser.add_argument("--results_dir", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--latent_dim", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--early_stopping_patience", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    run = train_autoencoder(**vars(parser.parse_args()))
    print(f"Best epoch {run['best_epoch']} · validation MSE {run['best_val_loss']:.6g}")
