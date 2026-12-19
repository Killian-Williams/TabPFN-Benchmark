# Experiment B: current dataset revision

Updated 2026-11-09. This document supersedes earlier dataset descriptions in the historical README/status material.

The active hotel input is `data/hotel_bookings.csv`, which contains **Resort Hotel only** (40,060 raw rows). `data/online_retail_II.xlsx` is absent; it has not been read as a hotel workbook or renamed. Online Retail II is retired from active defaults. Its code and old results remain historical evidence. The new shoppers input is `data/online_shoppers_intention.csv` (12,330 raw rows).

| CLI dataset key | Source | Target | Primary metric |
|---|---|---|---|
| `hotel` | `hotel_bookings.csv` | `is_canceled` (1 = canceled) | `log_loss`, lower is better |
| `shoppers` | `online_shoppers_intention.csv` | `Revenue` (1 = purchase) | `log_loss`, lower is better |

A/B/C retain Titanic, breast cancer and Olist orders, with their existing primary metrics. D now runs hotel and shoppers. Defaults, models and seed counts are unchanged apart from the dataset substitution. Protocol IDs are now `B-v3-resort-shoppers`, and every run records new source/code hashes. Old predictions cannot be reused as results for these changed sources. Output folders must be new; neither the old interrupted full D run nor prior smoke results were overwritten or resumed.

## Design

Nested observed-cell missingness at 0/5/10/20/30%, shared across models; the zero-missingness baseline is fitted once.

Shoppers uses ten numeric session aggregates and seven categorical features: Month, OperatingSystems, Browser, Region, TrafficType, VisitorType and Weekend. Boolean Revenue is validated and encoded as 0/1; it is never a predictor. Integer category codes are treated categorically. Raw exact duplicate records are removed once, keeping the first source index; missing numeric/categorical values are handled by training-only imputation. All seven original untuned models and fixed estimator seeds remain in use. Logistic regression uses scaled numeric features and one-hot categories; other models retain ordinal categories and TabPFN's categorical indices.

Shoppers contains only month labels, with no full dates or year and no visitor IDs. Row order is never treated as chronology. Its session aggregates, including PageValues, support a retrospective session-classification task, not a proven pre-session purchase forecast. Independence of repeat visitors is not established. Hotel remains a retrospective cancellation study; verified booking-time snapshots are unavailable. A/B/C preserve their existing hotel exclusions and deduplication; D preserves its stricter feature exclusions and raw-row deduplication. Consequently, the hotel populations and feature sets intentionally differ between A–C and D.

D keeps the internal condition key `chronological` for compatibility, but its shoppers configuration and graphs explicitly label that condition **Sep–Dec month cohort (no year)**. The internal generic target alias `is_canceled` in D's shoppers adapter equals Revenue; the configuration records the actual target as Revenue. The generic `date` column stores two-digit month codes for shoppers, never invented timestamps. Full holdouts are retained. The matched random reference has the same test row count and a different population; condition differences are descriptive, not a causal estimate of temporal shift.

All comparisons use the declared primary metric. Positive paired effects favor TabPFN (baseline log loss minus TabPFN log loss). Conditional bootstrap intervals resample held-out rows; they do not establish independence across visitors, calendar periods or repeated fits. The six baseline comparisons retain familywise adjustment and the predeclared 0.01 absolute threshold. No model, threshold or split is selected from observed test performance.

## Commands from the project root

```powershell
& '.\.venv\Scripts\python.exe' '.\experiment B\benchmark_b.py' --dataset shoppers --smoke --output '.\experiment B\runs\my_new_smoke'
& '.\.venv\Scripts\python.exe' '.\experiment B\benchmark_b.py' --dataset hotel --run --output '.\experiment B\runs\my_new_full'
```

Use `--dataset all` for the current active suite. Use a fresh output root for each independent run. Each root can hold one new hotel bundle and one new shoppers bundle. The new direct shopper launcher is `shoppers/shoppers_B.py`. Old retail launchers stop with a retirement message.

A–C audits now write to `audit_resort_shoppers_20261109` rather than overwriting old audits. Run those audits in A, B, C order to verify shared test membership. D's new design audit is `runs/design_audit_resort_shoppers_20261109`.

New validation smoke graphs are stored in `runs/resort_shoppers_smoke_20261109/<dataset>/` after successful validation. These are execution checks, not final research results. The exact validation results are recorded in the project-level `dataset_migration_20261109/VALIDATION.md`. Full research benchmarks on the revised datasets have not been launched by this code-update task.

Historical code/docs were archived in `dataset_migration_20261109/before_code_and_docs.zip`; its manifest inventories old result hashes and current data hashes. Source CSVs are unchanged by this update.
