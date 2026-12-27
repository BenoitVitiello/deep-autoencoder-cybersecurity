"""Run a reproducible CPU benchmark from the original UNSW-NB15 Parquet files."""

import argparse
from pathlib import Path
import sys

import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines import run_baselines
from src.evaluate import evaluate_autoencoder
from src.preprocessing import prepare_data
from src.reporting import write_report
from src.train import train_autoencoder


ROOT = Path(__file__).resolve().parents[1]


def run(archive, output_root, seed=42, epochs=50, target_fpr=0.05, update_readme=False):
    """Keep weights and prepared rows local. Only aggregate outputs are publishable."""
    if not 0 < target_fpr < 1:
        raise ValueError("The target false positive rate must be between zero and one.")
    if update_readme and Path(output_root).resolve() != ROOT:
        raise ValueError("Only results in the repository can update the README.")
    data = output_root / "data/processed"
    models = output_root / "models"
    results = output_root / "results"
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        summary = prepare_data(archive, data, random_state=seed)["summary"]
        train_autoencoder(data, models, results, seed=seed, num_epochs=epochs)
        evaluate_autoencoder(data, models / "autoencoder.pth", results, target_fpr=target_fpr)
        run_baselines(data, results, target_fpr=target_fpr, seed=seed)
    return write_report(summary, results, ROOT / "README.md" if update_readme else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/archive")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--target-fpr", type=float, default=0.05)
    parser.add_argument("--update-readme", action="store_true")
    print(run(**vars(parser.parse_args())))
