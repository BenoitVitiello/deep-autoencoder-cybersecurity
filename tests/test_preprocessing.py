"""Small synthetic fixtures for the preprocessing and storage contracts."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.data_loader import load_unsw_data
from src.preprocessing import (
    FEATURES,
    NUMERIC,
    load_preprocessed_data,
    prepare_data,
    transform_features,
)


def records(values):
    rows = pd.DataFrame({col: np.zeros(len(values)) for col in NUMERIC})
    rows["dur"] = np.asarray(values, dtype=float)
    rows["proto"] = "tcp"
    rows["service"] = "-"
    rows["state"] = "FIN"
    rows["id"] = np.arange(len(values))
    rows["label"] = 0
    rows["attack_cat"] = "Normal"
    return rows


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.saved = self.root / "processed"
        self.train = records([*range(20), 0, 1000])
        self.train.loc[21, ["proto", "label", "attack_cat"]] = ["train_attack_only", 1, "Other"]
        self.test = records([0, 100, 100, 100])
        self.test.loc[1:, "proto"] = "test_only"
        self.test.loc[1, ["label", "attack_cat"]] = [1, "Other"]

    def prepare(self):
        self.train.to_parquet(self.root / "UNSW_NB15_training-set.parquet", index=False)
        self.test.to_parquet(self.root / "UNSW_NB15_testing-set.parquet", index=False)
        return prepare_data(self.root, self.saved)

    def test_test_order_and_labels_are_preserved(self):
        data = self.prepare()
        self.assertEqual(len(FEATURES), 34)
        self.assertIn("is_sm_ips_ports", data["feature_names"])
        self.assertTrue({"id", "attack_cat", "label"}.isdisjoint(data["feature_names"]))
        np.testing.assert_array_equal(data["y_test"], self.test["label"])
        for split in ("train", "val"):
            self.assertTrue((data[f"y_{split}"] == 0).all())
        summary = data["summary"]
        self.assertEqual(summary["normal_duplicates_removed"], 1)
        self.assertEqual(summary["training_groups_matching_test_removed"], 1)
        self.assertEqual(summary["testing_source"]["conflicting_feature_groups"], 1)
        self.assertEqual(summary["sizes"], {"train": 15, "val": 4, "test": 4})
        self.assertEqual(summary["unknown_category_rows"]["test"], 3)
        rows = [set(map(bytes, data[f"X_{s}"])) for s in ("train", "val", "test")]
        self.assertTrue(rows[0].isdisjoint(rows[1] | rows[2]))
        self.assertTrue(rows[1].isdisjoint(rows[2]))

    def test_training_only_fit_and_round_trip(self):
        data = self.prepare()
        self.assertEqual(data["transform"]["categories"]["proto"], ["tcp"])
        self.assertAlmostEqual(float(data["X_train"][:, 0].mean()), 0.0, places=6)
        self.assertAlmostEqual(float(data["X_train"][:, 0].std()), 1.0, places=6)
        self.assertTrue((data["X_test"][1:, data["feature_names"].index("proto_tcp")] == 0).all())
        loaded = load_preprocessed_data(self.saved)
        self.assertEqual(data["summary"], loaded["summary"])
        unlabeled = self.test[FEATURES[::-1]]
        np.testing.assert_array_equal(
            transform_features(unlabeled, loaded["transform"]), data["X_test"]
        )
        self.assertFalse(list(self.saved.glob("*.pkl")))
        # Changing held-out labels or unseen categories must not change the fitted transform.
        self.test["label"] = 1 - self.test["label"]
        self.test.loc[1:, "proto"] = "different_test_only"
        self.assertEqual(self.prepare()["transform"], data["transform"])

    def test_float32_collision_is_removed_after_scaling(self):
        self.train = records([*range(20), 1.0 + 1e-12])
        self.test = records([1.0, 30.0])
        self.test.loc[1, "label"] = 1
        data = self.prepare()
        self.assertEqual(data["summary"]["training_groups_matching_test_removed"], 1)
        self.assertEqual(sum(data["summary"]["float32_collisions_removed"].values()), 1)
        self.assertEqual(len(data["X_train"]) + len(data["X_val"]), 19)
        load_preprocessed_data(self.saved)

    def test_invalid_source_data_is_rejected(self):
        for col, value, reason in [
            ("dur", np.inf, "Non-finite"),
            ("state", None, "Missing feature"),
            ("label", 2, "binary label"),
        ]:
            with self.subTest(col=col):
                original = self.test.copy()
                self.test.loc[0, col] = value
                with self.assertRaisesRegex(ValueError, reason):
                    self.prepare()
                self.test = original
        self.train = self.train.drop(columns=["is_sm_ips_ports"])
        with self.assertRaisesRegex(ValueError, "is_sm_ips_ports"):
            self.prepare()

    def test_missing_classes_and_corrupt_arrays_are_rejected(self):
        data = self.prepare()
        data["X_val"][0] = data["X_train"][0]
        np.save(self.saved / "X_val.npy", data["X_val"], allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            load_preprocessed_data(self.saved)
        self.test["label"] = 0
        with self.assertRaisesRegex(ValueError, "both normal and attack"):
            self.prepare()

    def test_loader_does_not_expose_local_paths(self):
        with self.assertRaises(FileNotFoundError) as caught:
            load_unsw_data(self.root)
        self.assertNotIn(str(self.root), str(caught.exception))
        self.prepare()
        output = StringIO()
        with redirect_stdout(output):
            load_unsw_data(self.root)
        self.assertNotIn(str(self.root), output.getvalue())


if __name__ == "__main__":
    unittest.main()
