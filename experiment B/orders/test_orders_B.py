"""Focused tests for exact Olist missingness and training-only preprocessing."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier

import orders_B as orders


class FailingClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        raise ValueError("Deliberate failure")


class OrdersMissingTests(unittest.TestCase):
    @staticmethod
    def raw_data():
        return pd.DataFrame([
            {
                "order_id": f"order-{i}", "customer_id": f"customer-{i}",
                "order_status": "canceled" if i % 10 == 0 else "delivered",
                "order_purchase_timestamp": pd.Timestamp("2017-01-01") + pd.Timedelta(hours=i),
                "order_estimated_delivery_date": pd.Timestamp("2017-01-11") + pd.Timedelta(hours=i),
                "order_approved_at": None, "order_delivered_carrier_date": None,
                "order_delivered_customer_date": None,
            } for i in range(1000)
        ])

    def test_preparation_labels_exclusions_missing_dates_and_disjoint_split(self):
        raw = self.raw_data()
        raw.loc[1, "order_status"] = "shipped"
        raw.loc[2, "order_estimated_delivery_date"] = pd.NaT
        frame, profile = orders.prepare_data(pd.concat([raw, raw.iloc[:1]], ignore_index=True))
        self.assertEqual(profile["excluded_status_rows"], 1)
        self.assertEqual(profile["exact_duplicates_removed"], 1)
        self.assertEqual(len(frame), 999)
        self.assertEqual(frame.is_canceled.sum(), 100)
        self.assertTrue(set(orders.FEATURES).isdisjoint(orders.EXCLUDED))
        self.assertTrue(pd.isna(frame.loc[2, "estimated_delivery_days"]))
        self.assertEqual(frame.loc[0, "estimated_delivery_days"], 10)
        changed = raw.copy()
        for column in ("order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date"):
            changed[column] = "not a date"
        actual, _ = orders.prepare_data(changed)
        pd.testing.assert_frame_equal(actual, frame)
        train, test = orders.make_pools(frame, 200, 100)
        repeated, fixed = orders.make_pools(frame, 200, 100)
        pd.testing.assert_frame_equal(train, repeated)
        pd.testing.assert_frame_equal(test, fixed)
        self.assertTrue(set(train.order_id).isdisjoint(test.order_id))
        for column, value in (("order_purchase_timestamp", pd.NaT),
                              ("order_estimated_delivery_date", pd.Timestamp("2016-01-01")),
                              ("order_id", None)):
            invalid = raw.copy()
            invalid.loc[0, column] = value
            with self.assertRaises(ValueError):
                orders.prepare_data(invalid)

    def test_exact_nested_masks_original_missing_and_unchanged_source(self):
        frame, _ = orders.prepare_data(self.raw_data())
        X = frame[list(orders.FEATURES)].iloc[:40].copy()
        X.loc[X.index[:3], "estimated_delivery_days"] = np.nan
        original = X.copy(deep=True)
        order = orders.missing_order(X, seed=42)
        np.testing.assert_array_equal(order, orders.missing_order(X, seed=42))
        self.assertFalse(np.array_equal(order, orders.missing_order(X, seed=43)))
        old = X.isna().to_numpy()
        previous = old
        for percentage in orders.MISSING_PERCENTAGES:
            masked = orders.mask_features(X, order, percentage)
            missing = masked.isna().to_numpy()
            self.assertEqual(int((missing & ~old).sum()), len(order) * percentage // 100)
            self.assertTrue(np.all(missing[previous]))
            pd.testing.assert_frame_equal(masked.where(~missing), X.where(~missing))
            previous = missing
        pd.testing.assert_frame_equal(X, original)
        pd.testing.assert_frame_equal(orders.mask_features(X, order, 0), original)
        with self.assertRaises(ValueError):
            orders.mask_features(X, order, 40)

    def test_training_only_medians_scaling_and_empty_features(self):
        frame, _ = orders.prepare_data(self.raw_data())
        train, test = orders.make_pools(frame, 200, 100)
        X = train[list(orders.FEATURES)]
        X = orders.mask_features(X, orders.missing_order(X, seed=42), 30)
        unseen = test[list(orders.FEATURES)].copy()
        unseen["estimated_delivery_days"] = 99999
        for name, pipeline in orders.build_models():
            imputer = clone(pipeline.steps[0][1]).fit(X)
            np.testing.assert_allclose(imputer.statistics_, X.median())
            self.assertTrue(np.isfinite(imputer.transform(unseen)).all(), name)
            if name == "Logistic regression":
                preprocessor = clone(pipeline[:-1]).fit(X)
                np.testing.assert_allclose(preprocessor.steps[1][1].mean_, imputer.transform(X).mean(axis=0))
            empty = X.copy()
            empty["estimated_delivery_days"] = np.nan
            values = clone(pipeline.steps[0][1]).fit(empty).transform(unseen)
            self.assertEqual(values.shape[1], 5)
            self.assertTrue(np.isfinite(values).all())

    def test_probability_order_threshold_and_undefined_precision(self):
        labels = np.array([0, 0, 1, 1])
        positive = np.array([0.1, 0.6, 0.4, 0.9])
        scores = np.column_stack([1 - positive, positive])
        actual = orders.evaluate(labels, scores, np.array([0, 1]))
        self.assertEqual(actual, orders.evaluate(labels, scores[:, ::-1], np.array([1, 0])))
        self.assertEqual(actual["roc_auc"], 0.75)
        self.assertEqual(actual["f1"], 0.5)
        equal = orders.evaluate(labels, np.tile([0.5, 0.5], (4, 1)), np.array([0, 1]))
        self.assertEqual(equal["predicted_cancellations"], 4)
        with self.assertLogs(orders.LOG, level="WARNING"):
            zero = orders.evaluate(labels, np.tile([0.9, 0.1], (4, 1)), np.array([0, 1]))
        self.assertFalse(zero["precision_defined"])
        self.assertEqual(zero["false_negatives"], 2)
        with self.assertRaises(ValueError):
            orders.evaluate(labels, np.full((4, 2), 0.9), np.array([0, 1]))

    def test_shared_masks_labels_fresh_models_and_csv_plot_values(self):
        fitted, predicted = [], []

        class RecordingDummy(DummyClassifier):
            def fit(self, X, y, **kwargs):
                fitted.append((self, X.copy(), y.copy()))
                return super().fit(X, y, **kwargs)

            def predict_proba(self, X):
                predicted.append(X.copy())
                return super().predict_proba(X)

        frame, _ = orders.prepare_data(self.raw_data())
        original = frame.copy(deep=True)
        train, test = orders.make_pools(frame, 200, 100)
        models = [(name, RecordingDummy(strategy="prior")) for name in orders.STYLES]
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch.object(orders, "build_models", return_value=models), self.assertLogs(orders.LOG, level="WARNING"):
                results = orders.run_benchmark(frame, output, 200, 100)
            self.assertEqual(len(results), 35)
            self.assertEqual(len({id(model) for model, _, _ in fitted}), 35)
            for level, percentage in enumerate(orders.MISSING_PERCENTAGES):
                X = train[list(orders.FEATURES)]
                expected = orders.mask_features(X, orders.missing_order(X, seed=42), percentage)
                test_X = test[list(orders.FEATURES)]
                expected_test = orders.mask_features(test_X, orders.missing_order(test_X, seed=43), percentage)
                for _, actual, labels in fitted[level * 7:(level + 1) * 7]:
                    pd.testing.assert_frame_equal(actual, expected)
                    pd.testing.assert_series_equal(labels, train.is_canceled)
                for actual in predicted[level * 7:(level + 1) * 7]:
                    pd.testing.assert_frame_equal(actual, expected_test)
            pd.testing.assert_frame_equal(frame, original)
            saved = pd.read_csv(output / "olist_missing_results.csv")
            fig = orders.create_plot(saved)
            for ax, metric in zip(fig.axes, orders.PLOT_METRICS):
                for line in ax.lines:
                    group = saved.loc[saved.model == line.get_label()].sort_values("missing_percentage")
                    np.testing.assert_array_equal(line.get_xdata(), group.missing_percentage)
                    np.testing.assert_allclose(line.get_ydata(), group[metric])
            plt.close(fig)
            for column, value in (("status", "failed"), ("training_rows", 999),
                                  ("test_sample_hash", "different"), ("macro_f1", np.nan),
                                  ("train_artificial_missing", -1), ("threshold", 0.6)):
                invalid = saved.copy()
                invalid.loc[0, column] = value
                with self.assertRaises(ValueError):
                    orders.validate_results(invalid)
            self.assertFalse((output / "olist_missing_results.csv.tmp").exists())

    def test_failures_persist_and_block_success_plot(self):
        frame, _ = orders.prepare_data(self.raw_data())
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            with (
                patch.object(orders, "build_models", return_value=[("Fails", FailingClassifier())]),
                self.assertLogs(orders.LOG, level="ERROR"),
            ):
                results = orders.run_benchmark(frame, output, 200, 100)
            self.assertEqual(len(results), 5)
            self.assertTrue(results.status.eq("failed").all())
            self.assertTrue(results.roc_auc.isna().all())
            self.assertEqual(len(pd.read_csv(output / "failures.csv")), 5)
            with self.assertRaises(ValueError):
                orders.create_plot(results)


if __name__ == "__main__":
    unittest.main()
