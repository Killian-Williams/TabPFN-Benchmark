"""Checks for Titanic's shared masks, original missing values and metrics."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier

import titanic_B as titanic


class FailingClassifier(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        raise ValueError("Deliberate failure")


class TitanicMissingTests(unittest.TestCase):
    @staticmethod
    def raw_data():
        return pd.DataFrame([
            {"PassengerId": i + 1, "Survived": int(i % 3 == 0), "Pclass": i % 3 + 1,
             "Sex": "female" if i % 2 else "male", "Age": np.nan if i % 5 == 0 else 20 + i % 40,
             "SibSp": i % 2, "Parch": 0, "Fare": float(10 + i % 20),
             "Embarked": np.nan if i % 7 == 0 else "S", "Name": f"Name {i}", "Ticket": str(i), "Cabin": None}
            for i in range(300)
        ])

    def test_preparation_exclusions_missing_values_and_fixed_split(self):
        raw = self.raw_data()
        frame, profile = titanic.prepare_data(pd.concat([raw, raw.iloc[:1]], ignore_index=True))
        self.assertEqual(len(frame), 300)
        self.assertEqual(profile["exact_duplicates_removed"], 1)
        self.assertEqual(profile["survived_rows"], 100)
        self.assertEqual(int(frame.Age.isna().sum()), 60)
        self.assertTrue(set(titanic.FEATURES).isdisjoint(titanic.EXCLUDED))
        train, test = titanic.make_pools(frame)
        repeat_train, repeat_test = titanic.make_pools(frame)
        self.assertEqual((len(train), len(test)), (240, 60))
        self.assertTrue(set(train.PassengerId).isdisjoint(test.PassengerId))
        pd.testing.assert_frame_equal(train, repeat_train)
        pd.testing.assert_frame_equal(test, repeat_test)
        smoke, smoke_test = titanic.make_pools(frame, True)
        self.assertEqual(len(smoke), 100)
        pd.testing.assert_frame_equal(test, smoke_test)
        for column, value in (("Survived", 2), ("PassengerId", None), ("Fare", np.inf)):
            invalid = raw.copy()
            invalid.loc[0, column] = value
            with self.assertRaises(ValueError):
                titanic.prepare_data(invalid)

    def test_exact_nested_masks_preserve_observed_values_and_original_missing(self):
        frame, _ = titanic.prepare_data(self.raw_data())
        X = frame[list(titanic.FEATURES)].iloc[:40].copy()
        original = X.copy(deep=True)
        order = titanic.missing_order(X, seed=42)
        np.testing.assert_array_equal(order, titanic.missing_order(X, seed=42))
        self.assertFalse(np.array_equal(order, titanic.missing_order(X, seed=43)))
        old = X.isna().to_numpy()
        previous = old
        for percentage in titanic.MISSING_PERCENTAGES:
            masked = titanic.mask_features(X, order, percentage)
            missing = masked.isna().to_numpy()
            self.assertEqual(int((missing & ~old).sum()), len(order) * percentage // 100)
            self.assertTrue(np.all(missing[previous]))
            pd.testing.assert_frame_equal(masked.where(~missing), X.where(~missing))
            previous = missing
        pd.testing.assert_frame_equal(X, original)
        pd.testing.assert_frame_equal(titanic.mask_features(X, order, 0), original)
        with self.assertRaises(ValueError):
            titanic.mask_features(X, order, 40)

    def test_training_only_imputation_encoding_scaling_and_empty_features(self):
        frame, _ = titanic.prepare_data(self.raw_data())
        train, test = titanic.make_pools(frame)
        X = train[list(titanic.FEATURES)]
        X = titanic.mask_features(X, titanic.missing_order(X, seed=42), 30)
        unseen = test[list(titanic.FEATURES)].copy()
        unseen["Age"], unseen["Sex"], unseen["Embarked"] = 99999, "UNSEEN", "UNSEEN"
        for name, pipeline in titanic.build_models():
            transformer = clone(pipeline.steps[0][1]).fit(X)
            numeric = transformer.named_transformers_["numeric"]
            imputer = numeric.steps[0][1] if hasattr(numeric, "steps") else numeric
            np.testing.assert_allclose(imputer.statistics_, X[list(titanic.NUMERIC)].median())
            categorical = transformer.named_transformers_["categorical"]
            self.assertEqual(categorical.steps[0][1].statistics_[1], "S")
            if hasattr(numeric, "steps"):
                np.testing.assert_allclose(numeric.steps[1][1].mean_,
                                           imputer.transform(X[list(titanic.NUMERIC)]).mean(axis=0))
            transformed = transformer.transform(unseen)
            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()
            self.assertTrue(np.isfinite(transformed).all(), name)
            empty = X.copy()
            empty["Age"], empty["Embarked"] = np.nan, np.nan
            values = clone(pipeline.steps[0][1]).fit(empty).transform(unseen)
            if hasattr(values, "toarray"):
                values = values.toarray()
            self.assertTrue(np.isfinite(values).all())
            if name == "TabPFN v2":
                self.assertEqual(values.shape[1], 7)
                self.assertEqual(pipeline.steps[-1][1].categorical_features_indices, [5, 6])

    def test_positive_probability_order_threshold_and_undefined_precision(self):
        labels = np.array([0, 0, 1, 1])
        positive = np.array([0.1, 0.6, 0.4, 0.9])
        scores = np.column_stack([1 - positive, positive])
        actual = titanic.evaluate(labels, scores, np.array([0, 1]))
        self.assertEqual(actual, titanic.evaluate(labels, scores[:, ::-1], np.array([1, 0])))
        self.assertEqual(actual["roc_auc"], 0.75)
        self.assertEqual(actual["f1"], 0.5)
        equal = titanic.evaluate(labels, np.tile([0.5, 0.5], (4, 1)), np.array([0, 1]))
        self.assertEqual(equal["predicted_survivors"], 4)
        with self.assertLogs(titanic.LOG, level="WARNING"):
            zero = titanic.evaluate(labels, np.tile([0.9, 0.1], (4, 1)), np.array([0, 1]))
        self.assertFalse(zero["precision_defined"])
        self.assertEqual(zero["false_negatives"], 2)
        with self.assertRaises(ValueError):
            titanic.evaluate(labels, np.full((4, 2), np.nan), np.array([0, 1]))

    def test_shared_masks_unchanged_labels_fresh_models_and_csv_plot_values(self):
        fitted, predicted = [], []

        class RecordingDummy(DummyClassifier):
            def fit(self, X, y, **kwargs):
                fitted.append((self, X.copy(), y.copy()))
                return super().fit(X, y, **kwargs)

            def predict_proba(self, X):
                predicted.append(X.copy())
                return super().predict_proba(X)

        frame, _ = titanic.prepare_data(self.raw_data())
        original = frame.copy(deep=True)
        train, test = titanic.make_pools(frame)
        models = [(name, RecordingDummy(strategy="prior")) for name in titanic.STYLES]
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch.object(titanic, "build_models", return_value=models), self.assertLogs(titanic.LOG, level="WARNING"):
                results = titanic.run_benchmark(frame, output)
            self.assertEqual(len(results), 35)
            self.assertEqual(len({id(model) for model, _, _ in fitted}), 35)
            for level, percentage in enumerate(titanic.MISSING_PERCENTAGES):
                X = train[list(titanic.FEATURES)]
                expected = titanic.mask_features(X, titanic.missing_order(X, seed=42), percentage)
                test_X = test[list(titanic.FEATURES)]
                expected_test = titanic.mask_features(test_X, titanic.missing_order(test_X, seed=43), percentage)
                for _, actual, labels in fitted[level * 7:(level + 1) * 7]:
                    pd.testing.assert_frame_equal(actual, expected)
                    pd.testing.assert_series_equal(labels, train.Survived)
                for actual in predicted[level * 7:(level + 1) * 7]:
                    pd.testing.assert_frame_equal(actual, expected_test)
            pd.testing.assert_frame_equal(frame, original)
            saved = pd.read_csv(output / "titanic_missing_results.csv")
            fig = titanic.create_plot(saved)
            for ax, metric in zip(fig.axes, titanic.PLOT_METRICS):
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
                    titanic.validate_results(invalid)
            self.assertFalse((output / "titanic_missing_results.csv.tmp").exists())

    def test_failures_persist_and_block_success_plot(self):
        frame, _ = titanic.prepare_data(self.raw_data())
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            with (
                patch.object(titanic, "build_models", return_value=[("Fails", FailingClassifier())]),
                self.assertLogs(titanic.LOG, level="ERROR"),
            ):
                results = titanic.run_benchmark(frame, output)
            self.assertEqual(len(results), 5)
            self.assertTrue(results.status.eq("failed").all())
            self.assertTrue(results.roc_auc.isna().all())
            self.assertEqual(len(pd.read_csv(output / "failures.csv")), 5)
            with self.assertRaises(ValueError):
                titanic.create_plot(results)


if __name__ == "__main__":
    unittest.main()
