"""Verify the checked-in measurements using only published aggregate results."""

import csv
import hashlib
import json
from pathlib import Path
import unittest

from src.reporting import FIGURES, report_from_files

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


class ReportTests(unittest.TestCase):
    def test_readme_uses_current_measurements_and_figures(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(report_from_files(RESULTS), text)
        hashes = read("experiment")["figure_sha256"]
        for name in FIGURES:
            rel = f"results/figures/{name}.png"
            self.assertIn(rel, text)
            self.assertEqual(
                hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), hashes[f"{name}.png"]
            )

    def test_model_selection_and_sample_counts(self):
        data = read("experiment")["data"]
        history = read("training_history")
        self.assertEqual(history["input_dim"], data["input_dim"])
        self.assertEqual(history["best_val_loss"], min(history["val_losses"]))
        self.assertEqual(
            history["best_epoch"], history["val_losses"].index(history["best_val_loss"]) + 1
        )
        self.assertEqual(data["testing_source"]["rows"], data["sizes"]["test"])
        removed = (
            data["normal_duplicates_removed"]
            + data["training_groups_matching_test_removed"]
            + sum(data["float32_collisions_removed"].values())
        )
        self.assertEqual(
            data["training_source"]["normal"] - removed,
            data["sizes"]["train"] + data["sizes"]["val"],
        )

    def test_operating_points_and_alert_counts(self):
        test = read("experiment")["data"]["testing_source"]
        primary = read("autoencoder_metrics")
        points = read("operating_points")
        self.assertIn(primary, points)
        self.assertTrue({0.01, 0.05, 0.1}.issubset({p["target_validation_fpr"] for p in points}))
        baselines = read("baseline_metrics")
        for model in baselines:
            self.assertEqual(model["target_validation_fpr"], primary["target_validation_fpr"])
        for row in points + baselines:
            self.assertEqual(row["tp"] + row["fn"], test["attacks"])
            self.assertEqual(row["tn"] + row["fp"], test["normal"])
            self.assertAlmostEqual(row["test_fpr"], row["fp"] / test["normal"])
            self.assertAlmostEqual(row["recall"], row["tp"] / test["attacks"])
        with (RESULTS / "baseline_metrics.csv").open(newline="", encoding="utf-8") as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), len(baselines))
        for csv_row, entry in zip(table, baselines):
            self.assertEqual(csv_row["model"], entry["model"])
            for key, value in entry.items():
                if key != "model":
                    self.assertAlmostEqual(float(csv_row[key]), value)
