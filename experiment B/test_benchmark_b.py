"""Missingness-specific integrity checks. No pretrained inference needed."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

import benchmark_b as b


class IntegrityTests(unittest.TestCase):
    def features(self):
        return pd.DataFrame({"numeric": [1., np.nan, 3., 4., 5.], "category": ["a", "b", np.nan, "c", "d"]}, index=[10, 20, 30, 40, 50])

    def fixture(self, broken=False):
        frame = pd.DataFrame({"_y": np.tile([0, 1], 100), "_group": np.repeat(np.arange(100).astype(str), 2), "x": np.arange(200, dtype=float)})
        class Broken(ClassifierMixin, BaseEstimator):
            def fit(self, X, y): raise RuntimeError("deliberate failure")
        module = SimpleNamespace(FEATURES=["x"], build_models=lambda: [
            (b.REFERENCE, Broken() if broken else make_pipeline(SimpleImputer(), DummyClassifier(strategy="prior"))),
            ("Dummy (prior)", make_pipeline(SimpleImputer(), DummyClassifier(strategy="prior")))])
        return module, frame, {}

    def test_zero_is_exact_identity_including_dtypes(self):
        original = self.features()
        before = original.copy(deep=True)
        result = b.mask_features(original, b.missing_order(original, [201, 42, 101, 0]), 0)
        pd.testing.assert_frame_equal(result, original)
        pd.testing.assert_frame_equal(before, original)
        self.assertIsNot(result, original)

    def test_masks_nested_exact_counts_and_original_missingness(self):
        original = self.features()
        order = b.missing_order(original, [201, 42, 1])
        previous = original.isna().to_numpy()
        for rate in [0, 5, 10, 20, 30, 100]:
            result = b.mask_features(original, order, rate)
            missing = result.isna().to_numpy()
            self.assertTrue(np.all(~previous | missing))
            self.assertEqual(int(missing.sum()), 2 + 8*rate//100)
            self.assertTrue(result.index.equals(original.index))
            self.assertTrue(result.columns.equals(original.columns))
            pd.testing.assert_frame_equal(result.where(result.notna()), original.where(result.notna()))
            previous = missing

    def test_observed_only_and_seed_reproducibility(self):
        features = self.features()
        first = b.missing_order(features, [201, 42, 1])
        self.assertEqual(set(first), set(np.flatnonzero(features.notna().to_numpy().ravel())))
        np.testing.assert_array_equal(first, b.missing_order(features, [201, 42, 1]))
        self.assertFalse(np.array_equal(first, b.missing_order(features, [202, 42, 1])))
        self.assertFalse(np.array_equal(first, b.missing_order(features, [201, 42, 101, 0])))

    def test_invalid_masks_fail(self):
        features = self.features()
        order = b.missing_order(features, [1])
        for invalid in (order[:-1], np.zeros(len(order), dtype=int), order.astype(float)):
            with self.assertRaises(ValueError): b.mask_features(features, invalid, 30)
        for rate in (-1, 101, np.nan):
            with self.assertRaises(ValueError): b.mask_features(features, order, rate)

    def test_all_originally_missing_and_empty_feature_retention(self):
        frame = pd.DataFrame({"empty": [np.nan]*4, "some": [1., 2., 3., 4.]})
        masked = b.mask_features(frame, b.missing_order(frame, [1]), 100)
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.assertEqual(imputer.fit_transform(masked).shape, (4, 2))
        empty = masked.copy()
        pd.testing.assert_frame_equal(b.mask_features(empty, b.missing_order(empty, [1]), 30), empty)

    def test_baseline_not_replicated_across_mask_seeds(self):
        schedule = list(b.conditions(b.RATES, [201, 202, 203]))
        self.assertEqual(len(schedule), 13)
        self.assertEqual([c for c in schedule if c[0] == 0], [(0, -1)])

    def test_masks_reconstruct_from_saved_npz(self):
        features = self.features()
        order = b.missing_order(features, [201])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"mask.npz"
            np.savez_compressed(path, order=order)
            with np.load(path, allow_pickle=False) as saved:
                pd.testing.assert_frame_equal(b.mask_features(features, order, 30), b.mask_features(features, saved["order"], 30))

    def test_paired_rows_realign_and_reject_duplicates(self):
        first = pd.DataFrame({"source_index": [2, 1], "actual": [0, 1], "group": ["a", "b"], "probability": [.2, .8]})
        left, right = b.paired_rows(first, first.iloc[::-1])
        pd.testing.assert_frame_equal(left, right)
        with self.assertRaises(ValueError): b.paired_rows(first, pd.concat([first, first]))

    def test_end_to_end_repeated_masks_and_hash_guards(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(b.shared, "load_dataset", return_value=self.fixture()):
            output = Path(tmp)/"run"
            results = b.run_dataset("titanic", output, [42, 43], [101, 102], [201, 202], smoke=True, bootstrap=100)
            self.assertEqual(len(results), 24)
            self.assertEqual(int(results.missing_percentage.eq(0).sum()), 8)
            for _, group in results.groupby(["split_seed", "sample_seed", "mask_seed", "missing_percentage"]):
                self.assertEqual(group.train_mask_sha256.nunique(), 1)
                self.assertEqual(group.test_mask_sha256.nunique(), 1)
            members = pd.read_csv(output/"membership.csv")
            np.testing.assert_array_equal(members.actual, members.source_index % 2)
            predictions = pd.read_csv(output/"predictions.csv.gz")
            self.assertEqual(len(predictions), int(results.test_rows.sum()))
            self.assertFalse(predictions.duplicated(["split_seed", "sample_seed", "missing_percentage", "mask_seed", "model", "source_index"]).any())
            for seed, group in members.groupby("split_seed"):
                self.assertFalse(set(group[group.role.eq("train")].group) & set(group[group.role.eq("test")].group))
            self.assertTrue((output/"missingness_performance.png").exists())
            self.assertEqual(len(pd.read_csv(output/"paired_degradation.csv")), 2)
            self.assertEqual(pd.read_csv(output/"degradation_by_run.csv").degradation.abs().max(), 0)
            with self.assertRaises(FileExistsError): b.run_dataset("titanic", output, [42], [101], [201], smoke=True, bootstrap=100)
            path = next((output/"masks").glob("*.npz"))
            with path.open("ab") as f: f.write(b"altered")
            with self.assertRaisesRegex(ValueError, "hash mismatch"): b.analyze(output)

    def test_test_only_does_not_mask_training(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(b.shared, "load_dataset", return_value=self.fixture()):
            results = b.run_dataset("titanic", Path(tmp)/"run", [42], [101], [201], smoke=True, scope="test-only", bootstrap=100)
            self.assertTrue(results.train_artificial_missing.eq(0).all())
            self.assertTrue(results[results.missing_percentage.eq(30)].test_artificial_missing.gt(0).all())

    def test_failures_persist_and_block_graphs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(b.shared, "load_dataset", return_value=self.fixture(broken=True)):
            output = Path(tmp)/"run"
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                b.run_dataset("titanic", output, [42], [101], [201], smoke=True, bootstrap=100)
            self.assertEqual(len(pd.read_csv(output/"failures.csv")), 2)
            self.assertEqual(json.loads((output/"configuration.json").read_text())["status"], "incomplete")
            self.assertFalse((output/"missingness_performance.png").exists())
            with self.assertRaisesRegex(ValueError, "Incomplete"): b.analyze(output)

    def test_invalid_seed_lists_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/"run"
            for seeds in ([], [201, 201], [-1]):
                with self.assertRaises(ValueError): b.run_dataset("titanic", output, [42], [101], seeds)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
