"""Calibrate on normal validation rows, then report performance on held-out traffic."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.metrics import roc_curve
import torch
from torch.utils.data import DataLoader

if __package__:
    from .metrics import calibrate, compute_metrics, write_json
    from .model import DeepAutoencoder, get_reconstruction_error
    from .preprocessing import load_preprocessed_data
else:
    from metrics import calibrate, compute_metrics, write_json
    from model import DeepAutoencoder, get_reconstruction_error
    from preprocessing import load_preprocessed_data


ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, DARK = "#176b85", "#c65923", "#182c46"


def load_model(model_path, input_dim, device="cpu"):
    """Read only tensor weights. The first linear layers determine model dimensions."""
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    if state["encoder.0.weight"].shape[1] != input_dim:
        raise ValueError("The checkpoint does not match the preprocessed feature count.")
    model = DeepAutoencoder(input_dim=input_dim, latent_dim=state["decoder.0.weight"].shape[1])
    model.load_state_dict(state)
    return model.to(device).eval()


def plot_roc_curve(y_test, scores, metrics, path):
    fpr, tpr, _ = roc_curve(y_test, scores)
    fig = Figure(figsize=(6, 5), layout="constrained")
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], "--", color="#a4adb8", linewidth=1)
    ax.plot(fpr, tpr, color=BLUE, linewidth=2, label=f"ROC-AUC {metrics['roc_auc']:.3f}")
    # roc_curve uses >= and may drop intermediate points. Use actual predictions here.
    x, y = metrics["test_fpr"], metrics["recall"]
    ax.scatter(
        x,
        y,
        s=80,
        color=ORANGE,
        zorder=4,
        edgecolors="white",
        label=f"{x:.2%} false positives · {y:.2%} recall",
    )
    ax.set(
        title="Detection on held-out traffic",
        xlabel="False positive rate",
        ylabel="True positive rate (recall)",
        xlim=(-0.01, 1.01),
        ylim=(-0.01, 1.01),
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(path, dpi=160)


def plot_confusion_matrix(metrics, path):
    counts = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    rates = counts / counts.sum(axis=1, keepdims=True)
    fig = Figure(figsize=(5.4, 4.5), layout="constrained")
    ax = fig.subplots()
    ax.imshow(rates, vmin=0, vmax=1, cmap="Blues")
    for (row, col), value in np.ndenumerate(counts):
        rate = rates[row, col]
        ax.text(
            col,
            row,
            f"{value:,}\n{rate:.2%}",
            ha="center",
            va="center",
            fontsize=14,
            color="white" if rate > 0.6 else DARK,
        )
    ax.set_xticks([0, 1], labels=["Normal", "Attack"])
    ax.set_yticks([0, 1], labels=["Normal", "Attack"])
    ax.set(
        title="Test counts and percentages by row", xlabel="Predicted class", ylabel="Actual class"
    )
    fig.savefig(path, dpi=160)


def plot_error_distributions(val_scores, y_test, scores, threshold, path):
    """Show the whole score range, including the tail and any exact zeros."""
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.subplots()
    for values, name, color, style in (
        (val_scores, "Validation · normal", DARK, "--"),
        (scores[y_test == 0], "Test · normal", BLUE, "-"),
        (scores[y_test == 1], "Test · attack", ORANGE, "-"),
    ):
        x, counts = np.unique(values, return_counts=True)
        ax.step(
            x,
            1 - np.cumsum(counts) / len(values),
            where="post",
            label=name,
            color=color,
            linestyle=style,
            linewidth=2,
        )
    ax.axvline(
        threshold, color="#68255d", linestyle=":", linewidth=2, label=f"Threshold {threshold:.4g}"
    )
    ax.set_xscale("symlog", linthresh=max(threshold / 100, 1e-10))
    ax.set_xlim(0, 1.1 * max(val_scores.max(), scores.max(), 1e-9))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(
        title="Fraction of rows above each reconstruction error",
        xlabel="Mean squared error (symmetric log scale)",
        ylabel="Rows above error",
        ylim=(-0.02, 1.02),
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(path, dpi=160)


def evaluate_autoencoder(
    data_dir=ROOT / "data/processed",
    model_path=ROOT / "models/autoencoder.pth",
    results_dir=ROOT / "results",
    target_fpr=0.05,
    batch_size=256,
    device="cpu",
):
    """Write all metrics and figures for one validation-calibrated operating point."""
    data = load_preprocessed_data(data_dir)
    model = load_model(model_path, data["X_val"].shape[1], device)

    def errors(x):
        loader = DataLoader(torch.as_tensor(x, dtype=torch.float32), batch_size=batch_size)
        return get_reconstruction_error(model, loader, device)

    val_scores = errors(data["X_val"])
    # Fix all operating points before looking at test scores or labels.
    targets = sorted({0.01, 0.05, 0.10, target_fpr})
    calibrations = {t: calibrate(data["y_val"], val_scores, t) for t in targets}
    y_test = data["y_test"]
    scores = errors(data["X_test"])
    points = {
        t: {
            "model": "Deep Autoencoder",
            **calibration,
            **compute_metrics(y_test, scores, calibration["threshold"]),
        }
        for t, calibration in calibrations.items()
    }
    metrics = points[target_fpr]
    write_json(Path(results_dir) / "operating_points.json", list(points.values()))
    figures = Path(results_dir) / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_roc_curve(y_test, scores, metrics, figures / "roc_curve.png")
    plot_confusion_matrix(metrics, figures / "confusion_matrix.png")
    plot_error_distributions(
        val_scores, y_test, scores, metrics["threshold"], figures / "error_distributions.png"
    )
    write_json(Path(results_dir) / "autoencoder_metrics.json", metrics)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--model_path", type=Path, default=ROOT / "models/autoencoder.pth")
    parser.add_argument("--results_dir", type=Path, default=ROOT / "results")
    parser.add_argument("--target_fpr", type=float, default=0.05)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(evaluate_autoencoder(**vars(parser.parse_args())), indent=2))
