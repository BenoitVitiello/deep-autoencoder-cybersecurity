"""One calibration and scoring convention for all anomaly detectors."""

from pathlib import Path
import json

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def require_normal(labels, size, split):
    """Fail closed if a nominally normal partition contains attacks or missing labels."""
    y = np.asarray(labels)
    if size == 0 or y.shape != (size,) or not np.all(y == 0):
        raise ValueError(f"{split} must have one normal label (0) per row and be nonempty.")


def _scores(values):
    scores = np.asarray(values, dtype=np.float64)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Scores must be a nonempty vector of finite numbers.")
    return scores


def calibrate(y_val, val_scores, target_fpr=0.05):
    """Freeze a threshold before scoring the test set. Ties count as normal."""
    if not 0 < target_fpr < 1:
        raise ValueError("target_fpr must be strictly between 0 and 1.")
    scores = _scores(val_scores)
    require_normal(y_val, len(scores), "Validation")
    threshold = float(np.quantile(scores, 1.0 - target_fpr))
    return {
        "threshold": threshold,
        "target_validation_fpr": float(target_fpr),
        "validation_fpr": float(np.mean(scores > threshold)),
    }


def compute_metrics(y_test, test_scores, threshold):
    """Use one prediction vector for counts, rates and the marked ROC point."""
    scores = _scores(test_scores)
    y = np.asarray(y_test)
    if y.shape != scores.shape or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Test labels must align with scores and include both 0 and 1.")
    if not np.isfinite(threshold):
        raise ValueError("The calibrated threshold must be finite.")
    predictions = (scores > threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, predictions, labels=[0, 1]).ravel())
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tp + tn) / len(y),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn),
        "test_fpr": fp / (fp + tn),
        "f1_score": 2 * tp / (2 * tp + fp + fn),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
    }


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
