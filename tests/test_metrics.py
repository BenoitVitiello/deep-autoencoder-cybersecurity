"""Regression tests for scoring, batch weighting and checkpoint dimensions."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import load_model
from src.metrics import calibrate, compute_metrics
from src.model import DeepAutoencoder
from src.train import create_loaders, train_one_epoch, validate_one_epoch


class ScoreTests(unittest.TestCase):
    def test_strict_threshold_and_ties(self):
        info = calibrate([0, 0, 0, 0], [1, 2, 2, 3], target_fpr=0.5)
        self.assertEqual(info["threshold"], 2.0)
        self.assertEqual(info["validation_fpr"], 0.25)
        self.assertEqual(info["target_validation_fpr"], 0.5)
        metrics = compute_metrics([0, 0, 1, 1], [1, 2, 2, 3], info["threshold"])
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["test_fpr"], 0.0)

    def test_counts_at_actual_threshold_between_roc_points(self):
        metrics = compute_metrics([0, 1, 1, 0], [0.1, 0.2, 0.3, 0.4], 0.21)
        self.assertEqual([metrics[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 1, 1])
        for key in ("test_fpr", "precision", "recall", "accuracy", "f1_score", "roc_auc"):
            self.assertEqual(metrics[key], 0.5)
        self.assertAlmostEqual(metrics["average_precision"], (1 / 2 + 2 / 3) / 2)
        none = compute_metrics([0, 1], [0.0, 1.0], 1.0)
        self.assertEqual(none["precision"], 0.0)
        self.assertEqual(none["f1_score"], 0.0)

    def test_invalid_inputs(self):
        for labels, scores, target in [
            ([0, 1], [0, 1], 0.05),
            ([0], [1, 2], 0.05),
            ([], [], 0.05),
            ([0], [np.nan], 0.05),
            ([0], [1], 0),
            ([0], [1], 1),
        ]:
            with self.subTest(labels=labels, scores=scores, target=target):
                with self.assertRaises(ValueError):
                    calibrate(labels, scores, target)
        for labels in ([0, 0], [0, 2], [1], [1, 0, 0]):
            with self.assertRaises(ValueError):
                compute_metrics(labels, [1, 2], 1.5)


class TrainingTests(unittest.TestCase):
    def test_epoch_mean_weights_partial_batch_by_size(self):
        x = torch.zeros(3, 1)
        target = torch.tensor([[0.0], [0.0], [1.0]])
        model = torch.nn.Linear(1, 1, bias=False)
        opt = torch.optim.SGD(model.parameters(), lr=0.001)
        criterion = torch.nn.MSELoss()
        for size in (1, 2, 3):
            batches = DataLoader(TensorDataset(x, target), batch_size=size)
            val = validate_one_epoch(model, batches, criterion, "cpu")
            train = train_one_epoch(model, batches, criterion, opt, "cpu")
            self.assertAlmostEqual(val, 1 / 3)
            self.assertAlmostEqual(train, 1 / 3)

    def test_no_singleton_training_batch_and_no_dropped_rows(self):
        for size in range(2, 11):
            x = np.arange(size).reshape(-1, 1)
            train, val = create_loaders(x, x[:1], batch_size=3)
            batches = [batch for batch, _ in train]
            self.assertTrue(all(len(batch) >= 2 for batch in batches))
            self.assertEqual(len(train), len(batches))
            self.assertEqual(sorted(torch.cat(batches).flatten().tolist()), list(range(size)))
            self.assertEqual(len(val.dataset), 1)
        with self.assertRaises(ValueError):
            create_loaders(x, x[:1], batch_size=1)

    def test_checkpoint_dimensions_are_inferred_and_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "autoencoder.pth"
            original = DeepAutoencoder(input_dim=9, latent_dim=3).eval()
            torch.save(original.state_dict(), path)
            restored = load_model(path, input_dim=9)
            x = torch.randn(4, 9)
            self.assertEqual(restored.encode(x).shape, (4, 3))
            self.assertEqual(restored(x).shape, x.shape)
            torch.testing.assert_close(restored(x), original(x))
            with self.assertRaises(ValueError):
                load_model(path, input_dim=10)


if __name__ == "__main__":
    unittest.main()
