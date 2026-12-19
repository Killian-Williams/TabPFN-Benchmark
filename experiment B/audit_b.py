"""Audit full B split/feature/mask counts without fitting classifiers."""
import json
from pathlib import Path

import pandas as pd

import benchmark_b as b


def main():
    output = b.HERE/"audit_resort_shoppers_20261109"
    output.mkdir(exist_ok=False)
    datasets, splits, counts = [], [], []
    for dataset, spec in b.shared.SPECS.items():
        print("Auditing", dataset, flush=True)
        module, frame, profile = b.shared.load_dataset(dataset)
        features = list(module.FEATURES)
        datasets.append(dict(dataset=dataset, source=spec[1], source_sha256=b.shared.digest(b.ROOT/"data"/spec[1]),
                             eligible_rows=len(frame), positives=int(frame._y.sum()), features=json.dumps(features), profile=json.dumps(profile)))
        for split_seed in (42, 43, 44):
            pool, test = b.shared.split_data(frame, dataset, split_seed)
            member = b.membership(test, "test", split_seed).sort_values("source_index")
            path = output/f"{dataset}_test_{split_seed}.csv"
            member.to_csv(path, index=False)
            a_path = b.ROOT/"experiment A"/"audit_resort_shoppers_20261109"/path.name
            matched_a = "not checked: A audit absent"
            if a_path.is_file():
                a = pd.read_csv(a_path, dtype={"group": str}).drop(columns="training_percentage")
                pd.testing.assert_frame_equal(a.sort_values("source_index").reset_index(drop=True), member.reset_index(drop=True))
                matched_a = "identical test rows, labels and groups"
            splits.append(dict(dataset=dataset, split_seed=split_seed, train_available=len(pool), test_rows=len(test),
                               test_positives=int(test._y.sum()), test_groups=test._group.nunique(),
                               group_overlap=len(set(pool._group)&set(test._group)), a_test_comparison=matched_a,
                               membership_file=path.name, membership_sha256=b.shared.digest(path)))
            X_test = test[features]
            test_orders = {seed: b.missing_order(X_test, [seed, split_seed, 1]) for seed in (201, 202, 203)}
            for sample_seed in (101, 102, 103):
                _, train = next(b.shared.nested_samples(pool, sample_seed))
                X_train = train[features]
                train_orders = {seed:b.missing_order(X_train, [seed, split_seed, sample_seed, 0]) for seed in (201, 202, 203)}
                for rate, mask_seed in b.conditions(b.RATES, [201, 202, 203]):
                    seed = mask_seed if rate else 201
                    counts.append(dict(dataset=dataset, split_seed=split_seed, sample_seed=sample_seed, mask_seed=mask_seed,
                                       missing_percentage=rate, training_rows=len(train), training_positives=int(train._y.sum()),
                                       **b.missing_counts(X_train, train_orders[seed], rate, "train"),
                                       **b.missing_counts(X_test, test_orders[seed], rate, "test")))
    pd.DataFrame(datasets).to_csv(output/"dataset_manifest.csv", index=False)
    pd.DataFrame(splits).to_csv(output/"full_design_splits.csv", index=False)
    pd.DataFrame(counts).to_csv(output/"full_design_mask_counts.csv", index=False)
    print(pd.DataFrame(splits).drop(columns=["membership_file", "membership_sha256"]).to_string(index=False))


if __name__ == "__main__":
    main()
