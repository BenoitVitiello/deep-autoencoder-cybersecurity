"""Compare two normal-only baselines using the same scoring rules as the autoencoder."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

if __package__:
    from .metrics import calibrate, compute_metrics, require_normal, write_json
    from .preprocessing import load_preprocessed_data
else:
    from metrics import calibrate, compute_metrics, require_normal, write_json
    from preprocessing import load_preprocessed_data


ROOT = Path(__file__).resolve().parents[1]


def _evaluate(data, score, name, target_fpr):
    calibration = calibrate(data["y_val"], score(data["X_val"]), target_fpr)
    scores = score(data["X_test"])
    return {
        "model": name,
        **calibration,
        **compute_metrics(data["y_test"], scores, calibration["threshold"]),
    }


def run_baselines(
    data_dir=ROOT / "data/processed", results_dir=ROOT / "results", target_fpr=0.05, seed=42
):
    """Fit on normal training rows, calibrate on normal validation rows, then test."""
    data = load_preprocessed_data(data_dir)
    x_train = data["X_train"]
    require_normal(data["y_train"], len(x_train), "Training")
    forest = IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1).fit(x_train)
    pca = PCA(n_components=0.95, svd_solver="full").fit(x_train)

    def pca_error(x):
        reconstructed = pca.inverse_transform(pca.transform(x))
        return np.mean((x - reconstructed) ** 2, axis=1)

    # Lower IsolationForest scores indicate rarer samples. Reverse the sign.
    results = [
        _evaluate(data, lambda x: -forest.score_samples(x), "Isolation Forest", target_fpr),
        _evaluate(data, pca_error, "PCA Reconstruction", target_fpr),
    ]
    output = Path(results_dir)
    write_json(output / "baseline_metrics.json", results)
    table = pd.DataFrame(results)
    table.to_csv(output / "baseline_metrics.csv", index=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--results_dir", type=Path, default=ROOT / "results")
    parser.add_argument("--target_fpr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    print(run_baselines(**vars(parser.parse_args())).to_string(index=False))
