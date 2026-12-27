"""Generate the README result section directly from the measured scores."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

from .metrics import write_json

START = "<!-- measured-results:start -->"
END = "<!-- measured-results:end -->"
FIGURES = ("training_history", "roc_curve", "confusion_matrix", "error_distributions")


def result_section(summary, history, ae, baselines, points):
    """Use actual test rates and keep the validation target visibly separate."""
    sizes = summary["sizes"]
    source = summary["testing_source"]
    lines = [
        START,
        f"The model trained on **{sizes['train']:,} normal flows** with "
        f"{summary['input_dim']} encoded features. The validation set contained "
        f"{sizes['val']:,} normal flows. The test file retained all {sizes['test']:,} rows "
        f"({source['normal']:,} normal and {source['attacks']:,} attacks).",
        "",
        f"With a **{ae['target_validation_fpr']:.2%} validation false positive target**, "
        f"the autoencoder detected **{ae['tp']:,} attacks** and missed {ae['fn']:,}. "
        f"It flagged **{ae['fp']:,} normal flows** in the test file. "
        f"The observed false positive rate was {ae['validation_fpr']:.2%} on validation "
        f"and **{ae['test_fpr']:.2%} on test**.",
        "",
        "| Detector | ROC-AUC | Average precision | Precision | Recall | Test FPR |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in [ae, *baselines]:
        lines.append(
            f"| {row['model']} | {row['roc_auc']:.4f} | {row['average_precision']:.4f} | "
            f"{row['precision']:.2%} | {row['recall']:.2%} | {row['test_fpr']:.2%} |"
        )
    lines += [
        "",
        "### Autoencoder thresholds",
        "",
        "Each threshold comes from the same normal validation scores. "
        "Test scores are computed once for the selected checkpoint.",
        "",
        "| Validation target | MSE threshold | Test FPR | Recall | False alarms | Missed attacks |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for p in points:
        lines.append(
            f"| {p['target_validation_fpr']:.2%} | {p['threshold']:.6g} | {p['test_fpr']:.2%} | "
            f"{p['recall']:.2%} | {p['fp']:,} | {p['fn']:,} |"
        )
    lines += [
        "",
        f"Seed {history['seed']} · best checkpoint at epoch {history['best_epoch']} of "
        f"{history['num_epochs']} · {source['attacks'] / sizes['test']:.2%} of test flows "
        "are attacks. Precision depends on this prevalence.",
        END,
    ]
    return "\n".join(lines)


def report_from_files(results):
    def read(name):
        return json.loads((Path(results) / f"{name}.json").read_text(encoding="utf-8"))

    return result_section(
        read("experiment")["data"],
        read("training_history"),
        read("autoencoder_metrics"),
        read("baseline_metrics"),
        read("operating_points"),
    )


def write_report(summary, results, readme=None):
    results = Path(results)
    images = {
        f"{name}.png": hashlib.sha256(
            (results / "figures" / f"{name}.png").read_bytes()
        ).hexdigest()
        for name in FIGURES
    }
    packages = ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "torch", "matplotlib")
    write_json(
        results / "experiment.json",
        {
            "python": platform.python_version(),
            "packages": {name: version(name) for name in packages},
            "data": summary,
            "figure_sha256": images,
        },
    )
    section = report_from_files(results)
    if readme:
        path = Path(readme)
        text = path.read_text(encoding="utf-8")
        if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
            raise ValueError("Missing or out-of-order results markers in README")
        path.write_text(text.split(START)[0] + section + text.split(END)[1], encoding="utf-8")
    return section
