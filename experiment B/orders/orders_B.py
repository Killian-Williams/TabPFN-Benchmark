r"""B-v2 CLI: delegates to ../benchmark_b.py. See ../README.md.
The historical description below documents retained legacy APIs only,
not the current command-line protocol or output locations.

Experiment B: Olist cancellation classification with missing features.

From the project root:
    .\.venv\Scripts\python.exe "experiment B\orders\orders_B.py" --run
    .\.venv\Scripts\python.exe "experiment B\orders\orders_B.py" --smoke
    .\.venv\Scripts\python.exe "experiment B\orders\orders_B.py" --plot-only

Standalone executor; reads data\olist_orders_dataset.csv unchanged.
Reuse Olist A's preparation, split, predictors and seven untuned settings.
Canceled=1, delivered=0; exclude all other statuses. This is a retrospective
comparison conditioned on these outcomes, not a calibrated forecast for all
orders. Exclude IDs, status, raw dates and post-purchase approval/actual
shipping/delivery information, including their missingness. Features:
purchase year/month/weekday/hour and estimated delivery interval in days.
The estimated date is assumed to be the original promise, but unchanged
purchase-time snapshots cannot be verified. No other Olist tables joined.

Drop exact raw duplicates; reject missing/duplicated order IDs, invalid
purchase dates, malformed estimates and estimates preceding purchase.
Missing estimated dates remain missing for training-only imputation.
Stratified 80/20 split seed 42, then select 2,000 training / 1,000 fixed
test orders as in A. No replacement, balancing, tuning or threshold selection.

Remove 0/5/10/20/30% of ORIGINALLY OBSERVED predictor cells from BOTH splits,
before preprocessing. Exact added counts floor(observed * percentage / 100).
Independent seeded permutations (42 train, 43 test) yield nested masks,
shared by all models. Preserve existing missing cells and unchanged labels/
IDs. Calendar components count separately. 0% should match A's full-training
case. Fresh median imputation fitted on masked training only; scaling for
logistic regression only. Empty columns retained. This evaluates imputed
pipelines, not native missing-value support. TabPFN v2 uses one CPU estimator,
memory saving, no categorical indices, explicit CPU-size override above
1,000 training rows, and retained pretraining limits.

Class-1 probabilities for AP/ROC-AUC; >=0.5 for classification. Save
accuracy, Macro F1, log loss, cancellation F1/precision/recall, AP, ROC-AUC,
confusion counts, separate preprocessing-inclusive fit/predict times.
Undefined precision=0 with warning/flag. Very rare cancellations make
accuracy alone misleading; no single-seed uncertainty or ranking claims.

Outputs beside this script: 35 attempts, original/artificial/total missing
counts, shared row/mask hashes, membership, config/versions, failures and
CSV-derived PNG/SVG plots. Incremental .csv.tmp replaces final CSV after all
attempts; failed runs are recorded and block incomplete plots. Smoke uses
200 training/100 test orders in separate smoke folder. No mode prints help.
"""

import argparse
import hashlib
import json
import logging
import platform
import warnings
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostError
from lightgbm import LGBMClassifier
from lightgbm.basic import LightGBMError
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
from tabpfn.inference_config import InferenceConfig
from tabpfn.settings import settings
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]
MISSING_PERCENTAGES = (0, 5, 10, 20, 30)
FEATURES = ("purchase_year", "purchase_month", "purchase_weekday", "purchase_hour", "estimated_delivery_days")
EXCLUDED = ("order_id", "customer_id", "order_status", "order_purchase_timestamp",
            "order_approved_at", "order_delivered_carrier_date",
            "order_delivered_customer_date", "order_estimated_delivery_date")
METRICS = ("accuracy", "macro_f1", "log_loss", "f1", "precision", "recall", "average_precision", "roc_auc")
PLOT_METRICS = ("accuracy", "macro_f1", "average_precision")
STYLES = {
    "TabPFN v2": ("#0072B2", "o", "-"), "XGBoost": ("#D55E00", "s", "-"),
    "Logistic regression": ("#CC79A7", "P", "--"), "Random forest": ("#8064A2", "^", ":"),
    "LightGBM": ("#999999", "v", "-."), "CatBoost": ("#009E73", "D", "--"),
    "Dummy (prior)": ("#444444", "x", ":"),
}
LOG = logging.getLogger("olist_B")


def prepare_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    if not set(EXCLUDED).issubset(raw.columns):
        raise ValueError(f"Missing columns: {sorted(set(EXCLUDED).difference(raw.columns))}")
    if not raw.index.is_unique:
        raise ValueError("Source indices must be unique")
    profile = {
        "source_rows": len(raw), "missing_values": raw.isna().sum().to_dict(),
        "exact_duplicates_removed": int(raw.duplicated().sum()),
        "status_counts": raw.order_status.value_counts(dropna=False).to_dict(),
    }
    frame = raw.drop_duplicates().copy()
    if frame.order_id.isna().any() or frame.order_id.astype("string").str.strip().eq("").any():
        raise ValueError("Missing order IDs are not supported")
    if frame.order_id.duplicated().any():
        raise ValueError("Conflicting duplicate order IDs; resolve them before benchmarking")
    eligible = frame.order_status.isin(["canceled", "delivered"])
    profile["excluded_status_rows"] = int((~eligible).sum())
    frame = frame.loc[eligible].copy()
    frame["is_canceled"] = frame.order_status.eq("canceled").astype(int)
    purchase = pd.to_datetime(frame.order_purchase_timestamp, errors="coerce")
    estimate = pd.to_datetime(frame.order_estimated_delivery_date, errors="coerce")
    if purchase.isna().any():
        raise ValueError("Eligible orders contain invalid/missing purchase timestamps")
    if (frame.order_estimated_delivery_date.notna() & estimate.isna()).any():
        raise ValueError("Eligible orders contain malformed estimated delivery dates")
    interval = (estimate - purchase).dt.total_seconds() / 86400
    if interval.lt(0).any():
        raise ValueError("Estimated delivery precedes purchase for eligible orders")
    frame["purchase_year"] = purchase.dt.year
    frame["purchase_month"] = purchase.dt.month
    frame["purchase_weekday"] = purchase.dt.dayofweek
    frame["purchase_hour"] = purchase.dt.hour
    frame["estimated_delivery_days"] = interval
    if set(frame.is_canceled.unique()) != {0, 1}:
        raise ValueError("Both canceled and delivered classes are required")
    profile.update(eligible_rows=len(frame), date_min=str(purchase.min()), date_max=str(purchase.max()),
                   canceled_rows=int(frame.is_canceled.sum()), cancellation_rate=float(frame.is_canceled.mean()),
                   feature_missing_values=frame[list(FEATURES)].isna().sum().to_dict())
    return frame[["order_id", "is_canceled", *FEATURES]], profile


def stratified_sample(frame: pd.DataFrame, rows: int, seed: int = 42) -> pd.DataFrame:
    counts = frame.is_canceled.value_counts()
    if rows < 2 or rows > len(frame) or set(counts.index) != {0, 1}:
        raise ValueError(f"Cannot sample {rows} distinct two-class orders from {len(frame)}")
    if rows == len(frame):
        return frame.copy()
    positives = int(np.clip(round(rows * counts[1] / len(frame)), 1, rows - 1))
    if positives > counts[1] or rows - positives > counts[0]:
        raise ValueError("Insufficient orders in a class; no replacement allowed")
    return pd.concat([
        frame.loc[frame.is_canceled == 0].sample(n=rows - positives, random_state=seed),
        frame.loc[frame.is_canceled == 1].sample(n=positives, random_state=seed),
    ]).sample(frac=1, random_state=seed)


def make_pools(frame: pd.DataFrame, training_rows: int, test_rows: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not frame.index.is_unique or frame.order_id.duplicated().any():
        raise ValueError("Orders and source indices must be unique")
    train_pool, test_pool = train_test_split(frame, test_size=0.2, stratify=frame.is_canceled, random_state=42)
    train = stratified_sample(train_pool, training_rows)
    test = stratified_sample(test_pool, test_rows)
    if set(train.order_id).intersection(test.order_id):
        raise ValueError("Order overlap between training and test")
    return train, test


def build_models() -> list[tuple[str, Pipeline]]:
    tabpfn = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cpu", n_estimators=1)
    tabpfn.set_params(categorical_features_indices=[], memory_saving_mode=True)
    classifiers = [
        ("TabPFN v2", tabpfn),
        ("Logistic regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("Random forest", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)),
        ("XGBoost", XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", n_estimators=100, max_depth=3,
            learning_rate=0.1, tree_method="hist", device="cpu", random_state=42, n_jobs=1,
        )),
        ("LightGBM", LGBMClassifier(
            objective="binary", n_estimators=100, max_depth=3, num_leaves=7, learning_rate=0.1,
            device_type="cpu", random_state=42, n_jobs=1, verbosity=-1,
        )),
        ("CatBoost", CatBoostClassifier(
            iterations=100, depth=3, learning_rate=0.1, loss_function="Logloss", task_type="CPU",
            random_seed=42, thread_count=1, verbose=False, allow_writing_files=False,
        )),
        ("Dummy (prior)", DummyClassifier(strategy="prior", random_state=42)),
    ]
    return [
        (name, make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            *([StandardScaler()] if name == "Logistic regression" else []), classifier,
        ))
        for name, classifier in classifiers
    ]


def missing_order(X: pd.DataFrame, *, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(np.flatnonzero(X.notna().to_numpy().ravel()))


def mask_features(X: pd.DataFrame, order: np.ndarray, percentage: int) -> pd.DataFrame:
    if percentage not in MISSING_PERCENTAGES:
        raise ValueError(f"Unsupported missing percentage: {percentage}")
    mask = np.zeros(X.size, dtype=bool)
    mask[order[:len(order) * percentage // 100]] = True
    return X.mask(mask.reshape(X.shape))


def array_hash(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int64).tobytes()).hexdigest()


def evaluate(labels: np.ndarray, probabilities: np.ndarray, classes: np.ndarray) -> dict:
    if (
        labels.ndim != 1 or classes.shape != (2,) or set(classes) != {0, 1}
        or probabilities.shape != (len(labels), 2) or set(np.unique(labels)) != {0, 1}
        or not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1))
        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Expected both binary classes and valid two-class probabilities")
    scores = probabilities[:, np.flatnonzero(classes == 1)[0]]
    predictions = (scores >= 0.5).astype(int)
    if not predictions.any():
        LOG.warning("No cancellations predicted at 0.5; undefined precision recorded as zero")
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "log_loss": float(log_loss(labels, probabilities[:, np.argsort(classes)], labels=[0, 1])),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "average_precision": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)), "precision_defined": bool(predictions.any()),
        "predicted_cancellations": int(predictions.sum()),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
    }


def run_benchmark(frame: pd.DataFrame, output: Path, training_rows: int, test_rows: int) -> pd.DataFrame:
    train, test = make_pools(frame, training_rows, test_rows)
    models = build_models()
    train_X, test_X = train[list(FEATURES)], test[list(FEATURES)]
    train_order, test_order = missing_order(train_X, seed=42), missing_order(test_X, seed=43)
    membership = []
    for role, selected in (("train", train), ("test", test)):
        membership.append(pd.DataFrame({
            "role": role, "source_index": selected.index,
            "order_id": selected.order_id.to_numpy(), "is_canceled": selected.is_canceled.to_numpy(),
        }))
    pd.concat(membership, ignore_index=True).to_csv(output / "sample_membership.csv", index=False)
    results = []
    for percentage in MISSING_PERCENTAGES:
        masked_train = mask_features(train_X, train_order, percentage)
        masked_test = mask_features(test_X, test_order, percentage)
        metadata = {}
        for role, X, order, masked in (
            ("train", train_X, train_order, masked_train), ("test", test_X, test_order, masked_test),
        ):
            removed = len(order) * percentage // 100
            original = int(X.isna().to_numpy().sum())
            total = int(masked.isna().to_numpy().sum())
            if total != original + removed:
                raise ValueError(f"{role}: exact masking count check failed")
            metadata.update({
                f"{role}_observed_cells": len(order), f"{role}_original_missing": original,
                f"{role}_artificial_missing": removed, f"{role}_total_missing": total,
                f"{role}_mask_hash": array_hash(order[:removed]),
            })
        LOG.info("%s%% missing: %s training / %s test cells removed; %s/%s fixed orders",
                 percentage, metadata["train_artificial_missing"], metadata["test_artificial_missing"],
                 len(train), len(test))
        for name, template in models:
            LOG.info("Evaluating %s", name)
            row = {
                "model": name, "missing_percentage": percentage, "training_rows": len(train),
                "test_rows": len(test), "feature_columns": len(FEATURES),
                "train_canceled_rows": int(train.is_canceled.sum()),
                "test_canceled_rows": int(test.is_canceled.sum()),
                "train_cancellation_rate": float(train.is_canceled.mean()),
                "test_cancellation_rate": float(test.is_canceled.mean()),
                "training_sample_hash": array_hash(train.index.to_numpy()),
                "test_sample_hash": array_hash(test.index.to_numpy()), **metadata,
                "positive_class": 1, "threshold": 0.5, "status": "failed", "error": "", "warnings": "",
                **{key: np.nan for key in (*METRICS, "fitting_time_s", "prediction_time_s")},
            }
            stage = "fit"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    start = perf_counter()
                    model = clone(template)
                    model.fit(masked_train, train.is_canceled)
                    row["fitting_time_s"] = perf_counter() - start
                    stage = "predict"
                    start = perf_counter()
                    probabilities = model.predict_proba(masked_test)
                    row["prediction_time_s"] = perf_counter() - start
                    stage = "metrics"
                    row.update(evaluate(test.is_canceled.to_numpy(), np.asarray(probabilities), np.asarray(model.classes_)))
                    row["status"] = "success"
                except (ValueError, RuntimeError, TypeError, MemoryError, OSError, CatBoostError, LightGBMError) as error:
                    if stage in ("fit", "predict"):
                        row["fitting_time_s" if stage == "fit" else "prediction_time_s"] = perf_counter() - start
                    row["error"] = f"{stage}: {type(error).__name__}: {error}"
                    LOG.exception("Recorded failed run: %s", row["error"])
            row["warnings"] = " | ".join(str(w.message) for w in caught)
            if row["warnings"]:
                LOG.warning("%s: %s", name, row["warnings"])
            results.append(row)
            pd.DataFrame(results).to_csv(output / "olist_missing_results.csv.tmp", index=False)
    (output / "olist_missing_results.csv.tmp").replace(output / "olist_missing_results.csv")
    result = pd.DataFrame(results)
    result.loc[result.status != "success"].to_csv(output / "failures.csv", index=False)
    return result


def validate_results(results: pd.DataFrame) -> None:
    required = {
        "model", "status", "missing_percentage", "training_rows", "test_rows", "feature_columns",
        "training_sample_hash", "test_sample_hash", "positive_class", "threshold", *PLOT_METRICS,
        *[f"{role}_{name}" for role in ("train", "test") for name in (
            "observed_cells", "original_missing", "artificial_missing", "total_missing", "mask_hash",
        )],
    }
    if not required.issubset(results.columns):
        raise ValueError(f"Missing result columns: {sorted(required.difference(results.columns))}")
    if (
        len(results) != 35 or not results.status.eq("success").all() or set(results.model) != set(STYLES)
        or results.duplicated(["model", "missing_percentage"]).any()
    ):
        raise ValueError("Expected all 35 successful model/missingness runs; inspect failures.csv")
    for name, group in results.groupby("model"):
        if sorted(group.missing_percentage) != list(MISSING_PERCENTAGES):
            raise ValueError(f"Incomplete missingness levels for {name}")
    for column in ("training_rows", "test_rows", "feature_columns", "training_sample_hash", "test_sample_hash"):
        if results[column].isna().any() or results[column].nunique() != 1:
            raise ValueError(f"Expected fixed {column}")
    if (
        not results.training_rows.ge(2).all() or not results.test_rows.ge(2).all()
        or not results.feature_columns.eq(len(FEATURES)).all()
        or not results.positive_class.eq(1).all() or not results.threshold.eq(0.5).all()
    ):
        raise ValueError("Invalid sample/feature counts, positive class or threshold")
    scores = results[list(PLOT_METRICS)].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Plot scores must be finite and in [0,1]")
    for role, row_column in (("train", "training_rows"), ("test", "test_rows")):
        observed, original = results[f"{role}_observed_cells"], results[f"{role}_original_missing"]
        expected = observed * results.missing_percentage // 100
        if (
            observed.isna().any() or original.isna().any()
            or observed.nunique() != 1 or original.nunique() != 1
            or not observed.ge(0).all() or not original.ge(0).all()
            or not (observed + original).eq(results[row_column] * len(FEATURES)).all()
            or not results[f"{role}_artificial_missing"].eq(expected).all()
            or not results[f"{role}_total_missing"].eq(original + expected).all()
            or results[f"{role}_mask_hash"].isna().any()
            or not results.groupby("missing_percentage")[f"{role}_mask_hash"].nunique().eq(1).all()
        ):
            raise ValueError(f"Inconsistent {role} missing counts or masks")


def create_plot(results: pd.DataFrame) -> Figure:
    validate_results(results)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    for name, group in results.groupby("model", sort=False):
        group = group.sort_values("missing_percentage")
        color, marker, linestyle = STYLES[name]
        for ax, metric in zip(axes, PLOT_METRICS):
            ax.plot(group.missing_percentage, group[metric], label=name, color=color,
                    marker=marker, linestyle=linestyle,
                    linewidth=2.8 if name in ("TabPFN v2", "XGBoost") else 1.6)
    for ax, label in zip(axes, ("Test accuracy", "Macro F1", "Average precision (AP)")):
        ax.set_xticks(MISSING_PERCENTAGES, labels=[f"{p}%" for p in MISSING_PERCENTAGES])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set(xlabel="Observed feature values artificially removed", ylabel=label, title=label, ylim=(0, 1.03))
        ax.grid(alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[1].legend(loc="best", title="Models", fontsize=8)
    first = results.iloc[0]
    fig.suptitle("Experiment B: Olist canceled vs delivered with missing features")
    fig.text(0.5, 0.025, f"Fixed {int(first.training_rows):,} training / {int(first.test_rows):,} test orders | "
             "Masks affect train and test | Original missing values retained | Single run per point",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    return fig


def plot_results(output: Path, *, show: bool = False) -> None:
    fig = create_plot(pd.read_csv(output / "olist_missing_results.csv"))
    for extension in ("png", "svg"):
        path = output / f"olist_missing_performance.{extension}"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        LOG.info("Graph saved to %s", path)
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--plot-only", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if not (args.run or args.smoke or args.plot_only):
        parser.print_help()
        return
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    output = Path(__file__).resolve().parent / ("smoke" if args.smoke else "")
    output.mkdir(exist_ok=True)
    if not args.plot_only:
        training_rows, test_rows = (200, 100) if args.smoke else (2000, 1000)
        limits = InferenceConfig.get_default("multiclass", ModelVersion.V2)
        if training_rows > limits.MAX_NUMBER_OF_SAMPLES or len(FEATURES) > limits.MAX_NUMBER_OF_FEATURES:
            raise ValueError("Samples exceed installed TabPFN v2 pretraining limits")
        source = ROOT / "data" / "olist_orders_dataset.csv"
        frame, profile = prepare_data(pd.read_csv(source))
        LOG.info("Dataset profile: %s", profile)
        configuration = {
            "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "experiment": "B", "smoke": args.smoke, "training_rows": training_rows, "test_rows": test_rows,
            "missing_percentages": MISSING_PERCENTAGES, "split_seed": 42, "test_fraction": 0.2,
            "train_mask_seed": 42, "test_mask_seed": 43, "threshold": 0.5, "positive_class": 1,
            "mask_scope": "Observed predictors in train and test; floor(observed * percentage / 100); nested masks",
            "target": "canceled=1 vs delivered=0; all other statuses excluded",
            "features": FEATURES, "excluded": EXCLUDED, "profile": profile, "python": platform.python_version(),
            "estimated_delivery_assumption": "Purchase-time promise; unchanged snapshot not verified",
            "cpu_large_dataset_override": training_rows > 1000,
            "versions": {name: version(name) for name in (
                "tabpfn", "scikit-learn", "pandas", "numpy", "xgboost", "lightgbm", "catboost", "matplotlib",
            )},
            "model_parameters": {name: model.get_params() for name, model in build_models()}, "status": "running",
        }
        config_path = output / "olist_missing_config.json"
        config_path.write_text(json.dumps(configuration, indent=2, default=str), encoding="utf-8")
        previous = settings.tabpfn.allow_cpu_large_dataset
        settings.tabpfn.allow_cpu_large_dataset = training_rows > 1000
        try:
            results = run_benchmark(frame, output, training_rows, test_rows)
        finally:
            settings.tabpfn.allow_cpu_large_dataset = previous
        failures = int(results.status.ne("success").sum())
        configuration.update(status="completed_with_failures" if failures else "completed", failures=failures)
        config_path.write_text(json.dumps(configuration, indent=2, default=str), encoding="utf-8")
        if failures:
            raise SystemExit(f"{failures} runs failed; inspect {output / 'failures.csv'}")
    plot_results(output, show=args.show)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmark_b import main as revised_main
    revised_main('orders')