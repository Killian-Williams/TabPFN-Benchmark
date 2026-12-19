"""Tests for exact shared masking and training-only imputed pipelines."""

import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier


spec = importlib.util.spec_from_file_location("cancer_B", Path(__file__).with_name("breast-cancer_B.py"))
if spec is None or spec.loader is None:
    raise ImportError("Cannot load standalone breast-cancer experiment")
cancer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cancer)


class FailingClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        raise ValueError("Deliberate failure")


class BreastCancerMissingTests(unittest.TestCase):
    @staticmethod
    def raw_data():
        frame = pd.DataFrame({
            name: np.arange(300, dtype=float) / (i + 1) for i, name in enumerate(cancer.FEATURES)
        })
        frame["id"] = np.arange(300)
        frame["diagnosis"] = ["M" if i % 3 == 0 else "B" for i in range(300)]
        return frame

    def test_preparation_labels_exclusions_and_disjoint_reproducible_split(self):
        raw = self.raw_data()
        frame, profile = cancer.prepare_data(pd.concat([raw, raw.iloc[:1]], ignore_index=True))
        self.assertEqual(profile["exact_duplicates_removed"], 1)
        self.assertEqual(profile["malignant_rows"], 100)
        self.assertTrue(set(cancer.FEATURES).isdisjoint(cancer.EXCLUDED))
        np.testing.assert_array_equal(frame.is_malignant, raw.diagnosis.eq("M").astype(int))
        train, test = cancer.make_pools(frame)
        repeated, fixed = cancer.make_pools(frame)
        self.assertEqual((len(train), len(test)), (240, 60))
        self.assertTrue(set(train.id).isdisjoint(test.id))
        pd.testing.assert_frame_equal(train, repeated)
        pd.testing.assert_frame_equal(test, fixed)
        smoke, smoke_test = cancer.make_pools(frame, True)
        self.assertEqual(len(smoke), 100)
        pd.testing.assert_frame_equal(test, smoke_test)
        for column, value in (("diagnosis", "X"), ("id", None), ("area_mean", np.inf)):
            bad = raw.copy()
            bad.loc[0, column] = value
            with self.assertRaises(ValueError):
                cancer.prepare_data(bad)

    def test_exact_nested_masks_original_missing_and_unchanged_source(self):
        frame, _ = cancer.prepare_data(self.raw_data())
        X = frame[list(cancer.FEATURES)].iloc[:40].copy()
        X.loc[X.index[:3], "radius_mean"] = np.nan
        original = X.copy(deep=True)
        order = cancer.missing_order(X, seed=42)
        np.testing.assert_array_equal(order, cancer.missing_order(X, seed=42))
        self.assertFalse(np.array_equal(order, cancer.missing_order(X, seed=43)))
        old = X.isna().to_numpy()
        previous = old
        for percentage in cancer.MISSING_PERCENTAGES:
            masked = cancer.mask_features(X, order, percentage)
            missing = masked.isna().to_numpy()
            self.assertEqual(int((missing & ~old).sum()), len(order) * percentage // 100)
            self.assertTrue(np.all(missing[previous]))
            pd.testing.assert_frame_equal(masked.where(~missing), X.where(~missing))
            previous = missing
        pd.testing.assert_frame_equal(X, original)
        pd.testing.assert_frame_equal(cancer.mask_features(X, order, 0), original)
        with self.assertRaises(ValueError):
            cancer.mask_features(X, order, 40)

    def test_training_only_medians_scaling_and_empty_features(self):
        frame, _ = cancer.prepare_data(self.raw_data())
        train, test = cancer.make_pools(frame)
        X = train[list(cancer.FEATURES)]
        X = cancer.mask_features(X, cancer.missing_order(X, seed=42), 30)
        unseen = test[list(cancer.FEATURES)].copy()
        unseen["radius_mean"] = 999999
        for name, pipeline in cancer.build_models():
            imputer = clone(pipeline.steps[0][1]).fit(X)
            np.testing.assert_allclose(imputer.statistics_, X.median())
            self.assertTrue(np.isfinite(imputer.transform(unseen)).all(), name)
            if name == "Logistic regression":
                preprocessor = clone(pipeline[:-1]).fit(X)
                np.testing.assert_allclose(preprocessor.steps[1][1].mean_, imputer.transform(X).mean(axis=0))
            empty = X.copy()
            empty["radius_mean"] = np.nan
            values = clone(pipeline.steps[0][1]).fit(empty).transform(unseen)
            self.assertEqual(values.shape[1], 30)
            self.assertTrue(np.isfinite(values).all())

    def test_probability_order_threshold_and_undefined_precision(self):
        labels = np.array([0, 0, 1, 1])
        positive = np.array([0.1, 0.6, 0.4, 0.9])
        scores = np.column_stack([1 - positive, positive])
        actual = cancer.evaluate(labels, scores, np.array([0, 1]))
        self.assertEqual(actual, cancer.evaluate(labels, scores[:, ::-1], np.array([1, 0])))
        self.assertEqual(actual["roc_auc"], 0.75)
        self.assertEqual(actual["f1"], 0.5)
        equal = cancer.evaluate(labels, np.tile([0.5, 0.5], (4, 1)), np.array([0, 1]))
        self.assertEqual(equal["predicted_malignant"], 4)
        with self.assertLogs(cancer.LOG, level="WARNING"):
            zero = cancer.evaluate(labels, np.tile([0.9, 0.1], (4, 1)), np.array([0, 1]))
        self.assertFalse(zero["precision_defined"])
        self.assertEqual(zero["false_negatives"], 2)
        with self.assertRaises(ValueError):
            cancer.evaluate(labels, np.full((4, 2), 0.9), np.array([0, 1]))

    def test_shared_masked_inputs_labels_fresh_models_and_csv_plot_values(self):
        fitted, predicted = [], []

        class RecordingDummy(DummyClassifier):
            def fit(self, X, y, **kwargs):
                fitted.append((self, X.copy(), y.copy()))
                return super().fit(X, y, **kwargs)

            def predict_proba(self, X):
                predicted.append(X.copy())
                return super().predict_proba(X)

        frame, _ = cancer.prepare_data(self.raw_data())
        original = frame.copy(deep=True)
        train, test = cancer.make_pools(frame)
        models = [(name, RecordingDummy(strategy="prior")) for name in cancer.STYLES]
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch.object(cancer, "build_models", return_value=models), self.assertLogs(cancer.LOG, level="WARNING"):
                results = cancer.run_benchmark(frame, output)
            self.assertEqual(len(results), 35)
            self.assertEqual(len({id(model) for model, _, _ in fitted}), 35)
            for level, percentage in enumerate(cancer.MISSING_PERCENTAGES):
                X = train[list(cancer.FEATURES)]
                expected = cancer.mask_features(X, cancer.missing_order(X, seed=42), percentage)
                test_X = test[list(cancer.FEATURES)]
                expected_test = cancer.mask_features(test_X, cancer.missing_order(test_X, seed=43), percentage)
                for _, actual, labels in fitted[level * 7:(level + 1) * 7]:
                    pd.testing.assert_frame_equal(actual, expected)
                    pd.testing.assert_series_equal(labels, train.is_malignant)
                for actual in predicted[level * 7:(level + 1) * 7]:
                    pd.testing.assert_frame_equal(actual, expected_test)
            pd.testing.assert_frame_equal(frame, original)
            saved = pd.read_csv(output / "breast_cancer_missing_results.csv")
            cancer.validate_results(saved)
            fig = cancer.create_plot(saved)
            for ax, metric in zip(fig.axes, cancer.PLOT_METRICS):
                for line in ax.lines:
                    group = saved.loc[saved.model == line.get_label()].sort_values("missing_percentage")
                    np.testing.assert_array_equal(line.get_xdata(), group.missing_percentage)
                    np.testing.assert_allclose(line.get_ydata(), group[metric])
            plt.close(fig)
            for column, value in (("status", "failed"), ("training_rows", 999),
                                  ("test_sample_hash", "different"), ("macro_f1", np.nan),
                                  ("train_artificial_missing", -1), ("threshold", 0.6)):
                bad = saved.copy()
                bad.loc[0, column] = value
                with self.assertRaises(ValueError):
                    cancer.validate_results(bad)
            self.assertFalse((output / "breast_cancer_missing_results.csv.tmp").exists())

    def test_failures_persist_and_block_success_plot(self):
        frame, _ = cancer.prepare_data(self.raw_data())
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            with (
                patch.object(cancer, "build_models", return_value=[("Fails", FailingClassifier())]),
                self.assertLogs(cancer.LOG, level="ERROR"),
            ):
                results = cancer.run_benchmark(frame, output)
            self.assertEqual(len(results), 5)
            self.assertTrue(results.status.eq("failed").all())
            self.assertTrue(results.roc_auc.isna().all())
            self.assertEqual(len(pd.read_csv(output / "failures.csv")), 5)
            with self.assertRaises(ValueError):
                cancer.create_plot(results)


if __name__ == "__main__":
    unittest.main()
