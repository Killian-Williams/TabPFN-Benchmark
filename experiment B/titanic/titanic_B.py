r"""B-v2 CLI: delegates to ../benchmark_b.py. See ../README.md.
The historical description below documents retained legacy APIs only,
not the current command-line protocol or output locations.

Experiment B: Titanic survival with artificially missing features.

From the project root:
    .\.venv\Scripts\python.exe "experiment B\titanic\titanic_B.py" --run
    .\.venv\Scripts\python.exe "experiment B\titanic\titanic_B.py" --smoke
    .\.venv\Scripts\python.exe "experiment B\titanic\titanic_B.py" --plot-only

Standalone executor; reads data\Titanic-Dataset.csv unchanged. Reuse A's
preparation, predictors, seven untuned configurations and stratified 80/20
split (seed 42). Survived=1 survived, 0 did not survive. Exclude PassengerId,
Name, Ticket, Cabin and target. Inputs: Pclass, Age, SibSp, Parch, Fare,
Sex, Embarked. Preserve existing missing Age/Embarked cells. Drop exact raw
duplicates; reject conflicting IDs, missing IDs, invalid target and
malformed/infinite numeric predictors. Supplied split: 712 training / 179 test.

Uniformly remove 0/5/10/20/30% of ORIGINALLY OBSERVED predictor cells from
both training and test BEFORE imputation. Exact added counts:
floor(observed_cells * percentage / 100). Independent permutations seeded
42 (train) and 43 (test) give nested masks; models share rows and masks.
Labels/IDs unchanged; pre-existing missing cells never selected again.
0% adds no missingness and matches A's full-training baseline.

Fresh median numeric/mode categorical imputation fit only on masked training.
Logistic: scaling/one-hot (unseen ignored). Others: ordinal encoding
(unseen=-1); TabPFN categorical indices [5,6]. Pclass remains numeric.
Empty features retained. This evaluates imputed pipelines, not native
missing-value support. TabPFN: public v2, one CPU estimator, memory saving,
pretraining/default CPU limits retained. No tuning, balancing, calibration
or threshold selection. Probability >=0.5 predicts survived. AP/ROC-AUC use
class-1 probabilities; undefined precision=0 with explicit flag and warning.

Save 35 attempts, original/artificial/total missing counts, row/mask hashes,
membership, failures, configuration/versions and CSV-derived PNG/SVG beside
this script. Incremental .csv.tmp replaces final CSV after all attempts;
failures stay recorded and block incomplete plots. Smoke uses 100 training
passengers and the same test split, in a separate smoke folder. No mode
prints help. Single-seed exploratory comparison, no uncertainty estimates;
families/ticket groups may span the split; no population-wide claims.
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
from sklearn.compose import ColumnTransformer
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
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
from tabpfn.inference_config import InferenceConfig
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]
MISSING_PERCENTAGES = (0, 5, 10, 20, 30)
NUMERIC = ("Pclass", "Age", "SibSp", "Parch", "Fare")
CATEGORICAL = ("Sex", "Embarked")
FEATURES = (*NUMERIC, *CATEGORICAL)
EXCLUDED = ("PassengerId", "Name", "Ticket", "Cabin", "Survived")
METRICS = ("accuracy", "macro_f1", "log_loss", "f1", "precision", "recall", "average_precision", "roc_auc")
PLOT_METRICS = ("accuracy", "macro_f1", "roc_auc")
STYLES = {
    "TabPFN v2": ("#0072B2", "o", "-"), "XGBoost": ("#D55E00", "s", "-"),
    "Logistic regression": ("#CC79A7", "P", "--"), "Random forest": ("#8064A2", "^", ":"),
    "LightGBM": ("#999999", "v", "-."), "CatBoost": ("#009E73", "D", "--"),
    "Dummy (prior)": ("#444444", "x", ":"),
}
LOG = logging.getLogger("titanic_B")


def prepare_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    required = {"PassengerId", "Survived", *FEATURES}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing columns: {sorted(required.difference(raw.columns))}")
    if not raw.index.is_unique:
        raise ValueError("Source row indices must be unique")
    profile = {
        "source_rows": len(raw), "missing_values": raw.isna().sum().to_dict(),
        "exact_duplicates_removed": int(raw.duplicated().sum()),
    }
    frame = raw.drop_duplicates().copy()
    if frame.PassengerId.isna().any() or frame.PassengerId.astype("string").str.strip().eq("").any():
        raise ValueError("Passenger IDs must not be missing")
    if frame.PassengerId.duplicated().any():
        raise ValueError("Conflicting duplicate PassengerId values")
    frame["Survived"] = pd.to_numeric(frame.Survived, errors="raise")
    if frame.Survived.isna().any() or set(frame.Survived.unique()) != {0, 1}:
        raise ValueError("Survived must contain both classes 0/1 and no missing labels")
    frame["Survived"] = frame.Survived.astype(int)
    for column in NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
        if np.isinf(frame[column].to_numpy(dtype=float)).any():
            raise ValueError(f"Infinite {column} values are not supported")
    for column in CATEGORICAL:
        frame[column] = frame[column].astype("string")
        frame[column] = frame[column].astype(object).where(frame[column].notna(), np.nan)
    profile.update(
        eligible_rows=len(frame), survived_rows=int(frame.Survived.sum()),
        survival_rate=float(frame.Survived.mean()),
        feature_missing_values=frame[list(FEATURES)].isna().sum().to_dict(),
    )
    return frame[["PassengerId", "Survived", *FEATURES]], profile


def stratified_sample(frame: pd.DataFrame, rows: int, seed: int = 42) -> pd.DataFrame:
    counts = frame.Survived.value_counts()
    if rows < 2 or rows > len(frame) or set(counts.index) != {0, 1}:
        raise ValueError(f"Cannot select {rows} distinct two-class passengers from {len(frame)}")
    if rows == len(frame):
        return frame.copy()
    positive = int(np.clip(round(rows * counts[1] / len(frame)), 1, rows - 1))
    if positive > counts[1] or rows - positive > counts[0]:
        raise ValueError("Insufficient passengers in a class; no replacement allowed")
    return pd.concat([
        frame.loc[frame.Survived == 0].sample(n=rows - positive, random_state=seed),
        frame.loc[frame.Survived == 1].sample(n=positive, random_state=seed),
    ]).sample(frac=1, random_state=seed)


def make_pools(frame: pd.DataFrame, smoke: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not frame.index.is_unique or frame.PassengerId.duplicated().any():
        raise ValueError("Passenger IDs and source indices must be unique")
    train, test = train_test_split(frame, test_size=0.2, stratify=frame.Survived, random_state=42)
    if smoke:
        train = stratified_sample(train, min(100, len(train)))
    if set(train.PassengerId).intersection(test.PassengerId):
        raise ValueError("Passenger overlap between training and test")
    if set(train.Survived) != {0, 1} or set(test.Survived) != {0, 1}:
        raise ValueError("Both split populations must contain both target classes")
    return train, test


def build_models() -> list[tuple[str, Pipeline]]:
    ordinal = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), list(NUMERIC)),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        ), list(CATEGORICAL)),
    ])
    logistic = ColumnTransformer([
        ("numeric", make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
        ), list(NUMERIC)),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent", keep_empty_features=True),
            OneHotEncoder(handle_unknown="ignore"),
        ), list(CATEGORICAL)),
    ])
    tabpfn = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="cpu", n_estimators=1)
    tabpfn.set_params(categorical_features_indices=[5, 6], memory_saving_mode=True)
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
        (name, make_pipeline(clone(logistic if name == "Logistic regression" else ordinal), classifier))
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
        LOG.warning("No survivors predicted at 0.5; undefined precision recorded as zero")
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
        "predicted_survivors": int(predictions.sum()),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
    }


def run_benchmark(frame: pd.DataFrame, output: Path, *, smoke: bool = False) -> pd.DataFrame:
    train, test = make_pools(frame, smoke)
    limits = InferenceConfig.get_default("multiclass", ModelVersion.V2)
    if len(train) > min(1000, limits.MAX_NUMBER_OF_SAMPLES) or len(FEATURES) > limits.MAX_NUMBER_OF_FEATURES:
        raise ValueError("Data exceed TabPFN v2 pretraining/default CPU sample limits")
    models = build_models()
    train_X, test_X = train[list(FEATURES)], test[list(FEATURES)]
    train_order, test_order = missing_order(train_X, seed=42), missing_order(test_X, seed=43)
    membership = []
    for role, selected in (("train", train), ("test", test)):
        membership.append(pd.DataFrame({
            "role": role, "source_index": selected.index,
            "PassengerId": selected.PassengerId.to_numpy(), "Survived": selected.Survived.to_numpy(),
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
        LOG.info("%s%% missing: %s training / %s test cells removed; %s/%s fixed passengers",
                 percentage, metadata["train_artificial_missing"], metadata["test_artificial_missing"],
                 len(train), len(test))
        for name, template in models:
            LOG.info("Evaluating %s", name)
            row = {
                "model": name, "missing_percentage": percentage, "training_rows": len(train),
                "test_rows": len(test), "feature_columns": len(FEATURES),
                "train_survived_rows": int(train.Survived.sum()), "test_survived_rows": int(test.Survived.sum()),
                "train_survival_rate": float(train.Survived.mean()), "test_survival_rate": float(test.Survived.mean()),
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
                    model.fit(masked_train, train.Survived)
                    row["fitting_time_s"] = perf_counter() - start
                    stage = "predict"
                    start = perf_counter()
                    probabilities = model.predict_proba(masked_test)
                    row["prediction_time_s"] = perf_counter() - start
                    stage = "metrics"
                    row.update(evaluate(test.Survived.to_numpy(), np.asarray(probabilities), np.asarray(model.classes_)))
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
            pd.DataFrame(results).to_csv(output / "titanic_missing_results.csv.tmp", index=False)
    (output / "titanic_missing_results.csv.tmp").replace(output / "titanic_missing_results.csv")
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
    for ax, label in zip(axes, ("Test accuracy", "Macro F1", "ROC-AUC")):
        ax.set_xticks(MISSING_PERCENTAGES, labels=[f"{p}%" for p in MISSING_PERCENTAGES])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.set(xlabel="Observed feature values artificially removed", ylabel=label, title=label, ylim=(0, 1.03))
        ax.grid(alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[1].legend(loc="best", title="Models", fontsize=8)
    first = results.iloc[0]
    fig.suptitle("Experiment B: Titanic survival with missing features")
    fig.text(0.5, 0.025, f"Fixed {int(first.training_rows):,} training / {int(first.test_rows):,} test passengers | "
             "Masks affect train and test | Original missing values retained | Positive class: survived | Single run per point",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    return fig


def plot_results(output: Path, *, show: bool = False) -> None:
    fig = create_plot(pd.read_csv(output / "titanic_missing_results.csv"))
    for extension in ("png", "svg"):
        path = output / f"titanic_missing_performance.{extension}"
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
        source = ROOT / "data" / "Titanic-Dataset.csv"
        frame, profile = prepare_data(pd.read_csv(source))
        LOG.info("Dataset profile: %s", profile)
        train, test = make_pools(frame, args.smoke)
        configuration = {
            "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "experiment": "B", "smoke": args.smoke, "training_rows": len(train), "test_rows": len(test),
            "missing_percentages": MISSING_PERCENTAGES, "split_seed": 42, "test_fraction": 0.2,
            "train_mask_seed": 42, "test_mask_seed": 43, "threshold": 0.5, "positive_class": 1,
            "mask_scope": "Observed predictors in train and test; floor(observed * percentage / 100); nested masks",
            "target": "Survived: 1=survived, 0=did not survive", "features": FEATURES, "excluded": EXCLUDED,
            "profile": profile, "python": platform.python_version(), "cpu_large_dataset_override": False,
            "versions": {name: version(name) for name in (
                "tabpfn", "scikit-learn", "pandas", "numpy", "xgboost", "lightgbm", "catboost", "matplotlib",
            )},
            "model_parameters": {name: model.get_params() for name, model in build_models()}, "status": "running",
        }
        config_path = output / "titanic_missing_config.json"
        config_path.write_text(json.dumps(configuration, indent=2, default=str), encoding="utf-8")
        results = run_benchmark(frame, output, smoke=args.smoke)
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
    revised_main('titanic')