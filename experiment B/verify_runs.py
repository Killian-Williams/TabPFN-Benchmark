"""Verify B smoke reproduction or its 0% baseline against an A smoke run."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import benchmark_b as b


def check(reference, current, against_a=False, datasets=None):
    reports = []
    for dataset in (datasets or b.shared.SPECS):
        left, right = Path(reference)/dataset, Path(current)/dataset
        right_config, _ = b.verify_bundle(right)
        left_config = json.loads((left/"configuration.json").read_text())
        if not left_config["smoke"] or not right_config["smoke"]:
            raise ValueError("This comparison is restricted to bounded-size smoke bundles")
        if left_config["status"] != "complete":
            raise ValueError("Incomplete reference")
        for name, expected in left_config["output_sha256"].items():
            if b.shared.digest(left/name) != expected:
                raise ValueError("Changed reference evidence")
        for field in ("dataset", "source_sha256", "split_seeds", "sample_seeds", "model_seed", "versions"):
            if left_config[field] != right_config[field]:
                raise ValueError(f"Reference mismatch: {field}")
        if against_a and left_config["variant"] != "main":
            raise ValueError("A baseline must use the main model configuration")
        if not against_a:
            for field in ("scope", "mask_seeds", "missing_percentages", "features", "model_parameters"):
                if left_config[field] != right_config[field]:
                    raise ValueError(f"B protocol mismatch: {field}")
        old = pd.read_csv(left/left_config.get("predictions_file", "predictions.csv"), dtype={"group": str})
        new = pd.read_csv(right/right_config.get("predictions_file", "predictions.csv"), dtype={"group": str})
        keys = ["split_seed", "sample_seed", "model", "source_index"]
        if against_a:
            old = old[old.training_percentage.eq(100)].drop(columns="training_percentage")
            new = new[new.missing_percentage.eq(0)].drop(columns=["missing_percentage", "mask_seed"])
        else:
            keys += ["missing_percentage", "mask_seed"]
        old, new = [f.sort_values(keys).reset_index(drop=True) for f in (old, new)]
        if old.duplicated(keys).any() or new.duplicated(keys).any():
            raise ValueError("Duplicate prediction keys")
        pd.testing.assert_frame_equal(old.drop(columns="probability").sort_index(axis=1), new.drop(columns="probability").sort_index(axis=1))
        old_members = pd.read_csv(left/"membership.csv", dtype={"group": str})
        new_members = pd.read_csv(right/"membership.csv", dtype={"group": str})
        if against_a:
            old_members = old_members[old_members.role.eq("test") | old_members.training_percentage.eq(100)].drop(columns="training_percentage")
        membership_keys = ["split_seed", "sample_seed", "role", "source_index"]
        pd.testing.assert_frame_equal(old_members.sort_values(membership_keys).reset_index(drop=True).sort_index(axis=1),
                                      new_members.sort_values(membership_keys).reset_index(drop=True).sort_index(axis=1))
        if not against_a:
            pd.testing.assert_frame_equal(pd.read_csv(left/"mask_manifest.csv"), pd.read_csv(right/"mask_manifest.csv"))
            for name, value in left_config["output_sha256"].items():
                if name.endswith(".npz") and right_config["output_sha256"].get(name) != value:
                    raise ValueError(f"Mask order changed: {name}")
        difference = float(np.max(np.abs(old.probability-new.probability)))
        reports.append(dict(dataset=dataset, comparison="B 0% vs A full training" if against_a else "B reproduction",
                            prediction_records=len(new), maximum_absolute_probability_difference=difference,
                            tolerance=1e-10, passed=bool(np.isfinite(difference) and difference <= 1e-10)))
    result = pd.DataFrame(reports)
    result.to_csv(Path(current)/("a_baseline_comparison.csv" if against_a else "reproduction_comparison.csv"), index=False)
    print(result.to_string(index=False))
    if not result.passed.all():
        raise ValueError("Reproduction tolerance exceeded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--against-a", action="store_true")
    parser.add_argument("--datasets", nargs="+", choices=list(b.shared.SPECS))
    args = parser.parse_args()
    check(args.reference, args.current, args.against_a, args.datasets)
