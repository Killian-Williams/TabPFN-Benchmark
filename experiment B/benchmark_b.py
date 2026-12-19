"""Experiment B: repeated, paired missing-feature stress tests. See README.md."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.base import clone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "experiment A"))
import benchmark_a as shared

RATES = (0, 5, 10, 20, 30)
REFERENCE = shared.REFERENCE


def index_hash(values):
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def missing_order(features, seed_parts):
    observed = np.flatnonzero(features.notna().to_numpy().ravel())
    return np.random.default_rng(np.random.SeedSequence(seed_parts)).permutation(observed)


def mask_features(features, order, percentage):
    if not np.isfinite(percentage) or not 0 <= percentage <= 100:
        raise ValueError("Missing percentage must be in [0,100]")
    order = np.asarray(order)
    observed = np.flatnonzero(features.notna().to_numpy().ravel())
    if order.ndim != 1 or order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), observed):
        raise ValueError("Mask order must be a permutation of originally observed feature cells")
    count = int(len(order) * percentage // 100)
    if count == 0:
        return features.copy()
    mask = np.zeros(features.shape, dtype=bool)
    mask.ravel()[order[:count]] = True
    return features.mask(pd.DataFrame(mask, index=features.index, columns=features.columns))


def missing_counts(features, order, percentage, prefix):
    original = int(features.isna().to_numpy().sum())
    count = int(len(order) * percentage // 100)
    return {f"{prefix}_original_missing": original, f"{prefix}_observed_cells": len(order),
            f"{prefix}_artificial_missing": count, f"{prefix}_total_missing": original + count,
            f"{prefix}_mask_sha256": index_hash(order[:count])}


def conditions(rates, mask_seeds):
    # Baseline has no stochastic masking: fit it once, not once per mask seed.
    yield 0, -1
    for seed in mask_seeds:
        for rate in rates:
            if rate:
                yield rate, seed


def membership(frame, role, split_seed, sample_seed=-1):
    return shared.membership(frame, role, split_seed, sample_seed).drop(columns="training_percentage")


def run_dataset(dataset, output, split_seeds=(42, 43, 44), sample_seeds=(101, 102, 103),
                mask_seeds=(201, 202, 203), smoke=False, scope="both", bootstrap=2000):
    from tabpfn.settings import settings
    from threadpoolctl import threadpool_limits
    import torch

    if scope not in ("both", "test-only") or bootstrap < 100:
        raise ValueError("Require supported masking scope and >=100 bootstrap draws")
    for seeds in (split_seeds, sample_seeds, mask_seeds):
        if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
            raise ValueError("Require distinct nonnegative seeds in each seed list")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    shared.write_json(output / "configuration.json", dict(status="preparing", dataset=dataset))
    (output / "masks").mkdir()
    module, frame, profile = shared.load_dataset(dataset)
    features = list(module.FEATURES)
    models = shared.models_for(module)
    rates = [0, 30] if smoke else list(RATES)
    schedule = list(conditions(rates, mask_seeds))
    config = dict(protocol="B-v3-resort-shoppers", dataset=dataset, smoke=smoke, scope=scope,
                  created_utc=datetime.now(timezone.utc).isoformat(), status="running",
                  split_seeds=list(split_seeds), sample_seeds=list(sample_seeds), mask_seeds=list(mask_seeds),
                  missing_percentages=rates, baseline_mask_seed=-1, model_seed=42, features=features,
                  primary_metric=shared.SPECS[dataset][4], practical_threshold=.01,
                  inference_missing_percentage=30, bootstrap=bootstrap, bootstrap_seed=20261104,
                  threads=1, prediction_batch_size=512, models=[name for name, _ in models],
                  predictions_file="predictions.csv.gz",
                  source_sha256=shared.digest(ROOT / "data" / shared.SPECS[dataset][1]), profile=profile,
                  code_sha256={str(p.relative_to(ROOT)): shared.digest(p)
                               for folder in (HERE, ROOT / "experiment A") for p in folder.rglob("*.py")
                               if "__pycache__" not in p.parts},
                  versions={p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "tabpfn", "torch", "xgboost", "lightgbm", "catboost")},
                  python=sys.version, platform=platform.platform(), processor=platform.processor(),
                  model_parameters={name: model.get_params(deep=True) for name, model in models},
                  mask_rng="NumPy SeedSequence: train=[mask,split,sample,0], test=[mask,split,1]; row-major observed-cell permutations")
    shared.write_json(output / "configuration.json", config)
    rows, members, manifests = [], [], []
    previous = settings.tabpfn.allow_cpu_large_dataset
    previous_threads = torch.get_num_threads()
    settings.tabpfn.allow_cpu_large_dataset = True
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            for split_seed in split_seeds:
                train_pool, test = shared.split_data(frame, dataset, split_seed, smoke)
                members.append(membership(test, "test", split_seed))
                test_features = test[features]
                test_orders = {seed: missing_order(test_features, [seed, split_seed, 1]) for seed in mask_seeds}
                for seed, order in test_orders.items():
                    np.savez_compressed(output / "masks" / f"test_split{split_seed}_mask{seed}.npz", order=order)
                for sample_seed in sample_seeds:
                    _, train = next(shared.nested_samples(train_pool, sample_seed, smoke))
                    members.append(membership(train, "train", split_seed, sample_seed))
                    pd.concat(members).to_csv(output / "membership.csv", index=False)
                    train_features = train[features]
                    train_orders = {seed: missing_order(train_features, [seed, split_seed, sample_seed, 0]) for seed in mask_seeds}
                    for seed, order in train_orders.items():
                        np.savez_compressed(output / "masks" / f"train_split{split_seed}_sample{sample_seed}_mask{seed}.npz", order=order)
                    for rate, mask_seed in schedule:
                        seed = mask_seed if rate else mask_seeds[0]
                        train_rate = rate if scope == "both" else 0
                        X_train = mask_features(train_features, train_orders[seed], train_rate)
                        X_test = mask_features(test_features, test_orders[seed], rate)
                        key = dict(split_seed=split_seed, sample_seed=sample_seed, missing_percentage=rate, mask_seed=mask_seed)
                        mask_record = dict(**key, **missing_counts(train_features, train_orders[seed], train_rate, "train"),
                                           **missing_counts(test_features, test_orders[seed], rate, "test"))
                        manifests.append(mask_record)
                        pd.DataFrame(manifests).to_csv(output / "mask_manifest.csv", index=False)
                        for name, template in models:
                            row = dict(dataset=dataset, **key, model=name, training_rows=len(train),
                                       training_positives=int(train._y.sum()), test_rows=len(test), test_positives=int(test._y.sum()),
                                       test_groups=test._group.nunique(), **{k:v for k,v in mask_record.items() if k not in key},
                                       status="failed", error="")
                            print(f"{dataset} split={split_seed} sample={sample_seed} missing={rate}% mask={mask_seed} {name}", flush=True)
                            try:
                                model = clone(template)
                                start = perf_counter()
                                model.fit(X_train, train._y)
                                row["fit_seconds"] = perf_counter() - start
                                if name == REFERENCE and "checkpoint_sha256" not in config:
                                    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
                                    path = getattr(estimator, "model_path", None)
                                    config["checkpoint_sha256"] = {str(path): shared.digest(path)} if isinstance(path, (str, Path)) and Path(path).is_file() else {}
                                start = perf_counter()
                                probabilities = shared.positive_probabilities(model, X_test)
                                row["predict_seconds"] = perf_counter() - start
                                row["total_seconds"] = row["fit_seconds"] + row["predict_seconds"]
                                row.update(shared.scores(test._y, probabilities), status="ok")
                                pred = membership(test, "test", split_seed, sample_seed).drop(columns="role")
                                pred["missing_percentage"], pred["mask_seed"] = rate, mask_seed
                                pred["model"], pred["probability"] = name, probabilities
                                prediction_path = output / config["predictions_file"]
                                pred.to_csv(prediction_path, mode="a", header=not prediction_path.exists(), index=False,
                                            compression={"method": "gzip", "compresslevel": 1, "mtime": 0})
                            except Exception as exc:
                                row["error"] = f"{type(exc).__name__}: {exc}"
                                with (output / "errors.log").open("a", encoding="utf-8") as f:
                                    traceback.print_exc(file=f)
                            rows.append(row)
                            pd.DataFrame(rows).to_csv(output / "results.csv", index=False)
    finally:
        settings.tabpfn.allow_cpu_large_dataset = previous
        torch.set_num_threads(previous_threads)
        expected = len(split_seeds)*len(sample_seeds)*len(schedule)*len(models)
        config["expected_attempts"] = expected
        config["status"] = "complete" if len(rows) == expected and all(r["status"] == "ok" for r in rows) else "incomplete"
        pd.DataFrame([r for r in rows if r["status"] != "ok"], columns=pd.DataFrame(rows).columns).to_csv(output / "failures.csv", index=False)
        config["output_sha256"] = {str(p.relative_to(output)): shared.digest(p) for p in output.rglob("*") if p.suffix in (".csv", ".npz", ".gz")}
        shared.write_json(output / "configuration.json", config)
    if config["status"] != "complete":
        raise RuntimeError(f"Incomplete benchmark; inspect {output}")
    analyze(output)
    return pd.DataFrame(rows)


def verify_bundle(output):
    output = Path(output)
    config = json.loads((output / "configuration.json").read_text())
    if config["status"] != "complete":
        raise ValueError("Incomplete run: summaries and graphs are blocked")
    for name, expected in config["output_sha256"].items():
        if shared.digest(output / name) != expected:
            raise ValueError(f"Evidence hash mismatch: {name}")
    results = pd.read_csv(output / "results.csv")
    keys = ["split_seed", "sample_seed", "missing_percentage", "mask_seed", "model"]
    expected_keys = {(s, t, rate, mask, model) for s in config["split_seeds"] for t in config["sample_seeds"]
                     for rate, mask in conditions(config["missing_percentages"], config["mask_seeds"]) for model in config["models"]}
    if results.duplicated(keys).any() or set(results[keys].itertuples(index=False, name=None)) != expected_keys or not results.status.eq("ok").all():
        raise ValueError("Attempt table is incomplete or contains duplicate/unexpected conditions")
    return config, results


def paired_rows(first, second):
    first = first.set_index("source_index").sort_index()
    second = second.set_index("source_index").sort_index()
    if (first.empty or not first.index.is_unique or not second.index.is_unique or not first.index.equals(second.index)
            or not first[["actual", "group"]].equals(second[["actual", "group"]])):
        raise ValueError("Predictions must pair on identical unique rows, labels and groups")
    return first, second


def analyze(output):
    output = Path(output)
    config, results = verify_bundle(output)
    metric = config["primary_metric"]
    baseline = results[results.missing_percentage.eq(0)][["split_seed", "sample_seed", "model", metric]].rename(columns={metric:"baseline_value"})
    effects = results.merge(baseline, on=["split_seed", "sample_seed", "model"], validate="many_to_one")
    effects["degradation"] = (effects[metric] - effects.baseline_value) * (1 if metric == "log_loss" else -1)
    effects.to_csv(output / "degradation_by_run.csv", index=False)
    summary = effects.groupby(["model", "missing_percentage"]).agg(
        metric_mean=(metric, "mean"), metric_sd=(metric, "std"), degradation_mean=("degradation", "mean"),
        degradation_sd=("degradation", "std"), total_seconds_mean=("total_seconds", "mean"), attempts=(metric, "count")).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    results[results.missing_percentage.gt(0)].groupby(["split_seed", "sample_seed", "model", "missing_percentage"])[metric].agg(["mean", "std", "count"]).to_csv(output / "mask_variability.csv")
    # Average mask repeats first, then describe training-sample variability within each split.
    mask_means = results.groupby(["split_seed", "sample_seed", "model", "missing_percentage"])[metric].mean().reset_index()
    mask_means.groupby(["split_seed", "model", "missing_percentage"])[metric].agg(["mean", "std", "count"]).to_csv(output / "training_sample_variability.csv")
    parts = []
    for chunk in pd.read_csv(output / config.get("predictions_file", "predictions.csv"), dtype={"group": str}, chunksize=100000):
        selected = chunk[(chunk.split_seed == config["split_seeds"][0]) & (chunk.sample_seed == config["sample_seeds"][0]) &
                         (chunk.missing_percentage.eq(0) | ((chunk.missing_percentage == config["inference_missing_percentage"]) &
                                                          (chunk.mask_seed == config["mask_seeds"][0])))]
        if not selected.empty:
            parts.append(selected)
    selected = pd.concat(parts, ignore_index=True)
    stressed = selected[selected.missing_percentage.eq(config["inference_missing_percentage"])]
    clean = selected[selected.missing_percentage.eq(0)]
    comparisons, degradation = [], []
    baselines = [m for m in config["models"] if m != REFERENCE]
    for name in baselines:
        ref, other = paired_rows(stressed[stressed.model.eq(REFERENCE)], stressed[stressed.model.eq(name)])
        interval = shared.paired_interval(ref.actual, ref.probability, other.probability, ref.group, metric, config["bootstrap"], family_size=len(baselines))
        comparisons.append(dict(model=name, **interval, primary_metric=metric, practical_threshold=config["practical_threshold"],
                                practically_supported=bool(interval["familywise_ci_low"] > config["practical_threshold"]),
                                family="baselines at 30% missingness; first predefined split/sample/mask; within dataset and scope"))
    for name in config["models"]:
        zero, corrupt = paired_rows(clean[clean.model.eq(name)], stressed[stressed.model.eq(name)])
        interval = shared.paired_interval(zero.actual, zero.probability, corrupt.probability, zero.group, metric, config["bootstrap"], family_size=len(config["models"]))
        degradation.append(dict(model=name, **interval, primary_metric=metric, effect_interpretation="positive means harm from 30% missingness",
                               family="models' degradation from 0% to 30%; first predefined split/sample/mask; within dataset and scope"))
    pd.DataFrame(comparisons).to_csv(output / "paired_comparisons.csv", index=False)
    pd.DataFrame(degradation).to_csv(output / "paired_degradation.csv", index=False)
    create_plot(summary, config, output)
    derived = ["summary.csv", "degradation_by_run.csv", "mask_variability.csv", "training_sample_variability.csv",
               "paired_comparisons.csv", "paired_degradation.csv", "missingness_performance.png", "missingness_performance.svg"]
    shared.write_json(output / "analysis_manifest.json", dict(
        created_utc=datetime.now(timezone.utc).isoformat(), configuration_sha256=shared.digest(output / "configuration.json"),
        analysis_code_sha256={"benchmark_b.py": shared.digest(Path(__file__)), "benchmark_a.py": shared.digest(Path(shared.__file__))},
        versions={p: version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")},
        derived_sha256={name: shared.digest(output/name) for name in derived}))


def create_plot(summary, config, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for name, rows in summary.groupby("model", sort=False):
        rows = rows.sort_values("missing_percentage")
        axes[0].errorbar(rows.missing_percentage, rows.metric_mean, yerr=rows.metric_sd.fillna(0), marker="o", capsize=2, label=name)
        axes[1].errorbar(rows.missing_percentage, rows.degradation_mean, yerr=rows.degradation_sd.fillna(0), marker="o", capsize=2, label=name)
        axes[2].plot(rows.total_seconds_mean, rows.metric_mean, marker="o", label=name)
    axes[0].set(xlabel="Additional observed feature cells masked (%)", ylabel=config["primary_metric"], title="Primary performance")
    axes[1].set(xlabel="Additional observed feature cells masked (%)", ylabel="Degradation from own 0% baseline (positive = worse)", title="Paired degradation")
    axes[1].axhline(0, color="gray", linewidth=.7)
    axes[2].set(xscale="log", xlabel="Mean fit + prediction seconds", ylabel=config["primary_metric"], title="Performance versus compute")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .005), ncol=7, fontsize=8)
    label = "SMOKE: execution check only" if config["smoke"] else "exploratory extension"
    fig.suptitle(f"{config.get('profile', {}).get('dataset_label', config['dataset'])} — {config['scope']} — {label}\nError bars: SD across available runs, not confidence intervals; absent when n=1")
    fig.tight_layout(rect=(0, .08, 1, 1))
    for extension in ("png", "svg"):
        fig.savefig(Path(output) / f"missingness_performance.{extension}", dpi=160)
    plt.close(fig)


def main(dataset_default=None):
    if dataset_default == "retail":
        raise SystemExit("Online Retail II is retired from the active suite; use --dataset shoppers on the canonical runner. Historical retail evidence is unchanged.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[*shared.SPECS, "all"], default=dataset_default or "all")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--analyze", type=Path)
    mode.add_argument("--resume", type=Path, help="Resume an interrupted dataset bundle using its saved configuration")
    mode.add_argument("--prepare-resume", type=Path, help="Validate and checkpoint existing evaluations without fitting")
    mode.add_argument("--resume-check", type=Path, help="Validate recoverability without fitting or creating a recovery bundle")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--sample-seeds", type=int, nargs="+", default=[101, 102, 103])
    parser.add_argument("--mask-seeds", type=int, nargs="+", default=[201, 202, 203])
    parser.add_argument("--scope", choices=["both", "test-only"], default="both")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    recovery = args.resume or args.prepare_resume or args.resume_check
    if recovery:
        allowed = {"--resume", "--prepare-resume", "--resume-check"}
        if any(value.startswith("--") and value.split("=", 1)[0] not in allowed for value in sys.argv[1:]):
            parser.error("Resume loads all settings from the saved bundle; do not pass dataset/output/seed/model overrides")
        from resume_b import recover
        recover(recovery, check_only=bool(args.resume_check), prepare_only=bool(args.prepare_resume))
        return
    if args.analyze:
        analyze(args.analyze)
        return
    for seeds in (args.split_seeds, args.sample_seeds, args.mask_seeds):
        if len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
            parser.error("Seed lists must be distinct and nonnegative")
    if args.bootstrap < 100:
        parser.error("Require >=100 bootstrap draws")
    output = args.output or HERE / "runs" / (("smoke_" if args.smoke else "full_") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    failures = []
    for dataset in shared.SPECS if args.dataset == "all" else [args.dataset]:
        try:
            run_dataset(dataset, output / dataset, args.split_seeds[:1] if args.smoke else args.split_seeds,
                        args.sample_seeds[:1] if args.smoke else args.sample_seeds,
                        args.mask_seeds[:2] if args.smoke else args.mask_seeds, args.smoke, args.scope, args.bootstrap)
        except Exception:
            traceback.print_exc()
            failures.append(dataset)
    if failures:
        raise SystemExit("Failed datasets: " + ", ".join(failures))
    print(f"Saved verified Experiment B bundles to {output}")


if __name__ == "__main__":
    main()
