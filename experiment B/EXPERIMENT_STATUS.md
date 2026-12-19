> **Dataset revision — 2026-11-09:** Active datasets now use Resort Hotel only (`hotel_bookings.csv`) and online shoppers (`online_shoppers_intention.csv`), both with primary metric `log_loss`. Online Retail II is retired. Historical results and counts below describe the previous data revision and are not new evidence. See [DATASET_UPDATE.md](DATASET_UPDATE.md) for the current protocol and validation.

# Experiment B evidence and verification — 4 November 2026

This record separates preserved exploratory evidence, execution verification,
design audits and unrun research. It does not claim a 9/10 research outcome or
that any classifier is superior.

## Original evidence preserved

All 58 pre-edit files were archived before code changes in
`exploratory_baseline_2026-11-04.zip`. Every archived file matches its SHA-256
in `baseline_manifest.csv`. Original source datasets were read unchanged.
Only the five original main B entry-point files changed; the existing result
tables, figures, legacy tests and separate statistical analyses remain intact.
`experiment_inventory.csv` lists preserved tables and hashes; historical code
versions are recorded as unknown where provenance was not originally saved.

| Dataset | Preserved main B result table | Revised smoke fits per environment | Full holdout at split seed 42 |
|---|---|---|---|
| Titanic | 35 rows / 7 models / 5 levels | 21/21 successful | 183 passengers, 75 survivors, 135 groups |
| Breast cancer | 35 rows / 7 models / 5 levels | 21/21 successful | 114 records, 42 malignant |
| Olist | 35 rows / 7 models / 5 levels | 21/21 successful | 19,421 orders, 125 canceled |
| Retail | 35 rows / 7 models / 5 levels | 21/21 successful | 210,435 lines, 3,741 cancellations, 10,725 invoices |
| Hotel | 35 rows / 7 models / 5 levels | 21/21 successful | 17,428 bookings, 4,754 canceled |

The original hotel entry point imported missing `hotel_common`; it now invokes
the canonical B runner using A's self-contained preparation/model functions.
Presence of historical CSV rows does not verify the historical generating code.
Original B baselines use earlier split/sample protocols and must not be labeled
as results from revised B.

## Verified implementation

- **12 new integrity tests passed** in both supplied environments. Checks cover
  exact zero-mask identity, original missingness, nested counts, deterministic
  independent streams, invalid mask rejection, empty-feature retention, saved
  mask reconstruction, baseline deduplication, row pairing, labels/group
  protection, compressed prediction append/read, incomplete-run guards,
  overwrite refusal, test-only scope, seed validation and changed-file detection.
  See `integrity_tests.log` and `second_environment_tests.log`.
- **36 legacy tests passed**, across all six existing B test scripts, including
  the historical Titanic McNemar and separate Olist test branch.
  See `legacy_test_verification.json`.
- **105 real-model smoke fits passed in each environment**, with zero failures.
  Initial execution: `runs/verification_smoke/` using `.venv-a-repro`.
  Compressed-output reproduction: `runs/reproduction_smoke/` using `.venv`.
- Reproduction matched **all 37,065 saved probabilities exactly** (maximum
  absolute difference zero; tolerance fixed at `1e-10`). Train/test memberships,
  mask manifests and saved mask-order hashes also matched. These records include
  repeated predictions and are not 37,065 independent observations.
  See `runs/reproduction_smoke/reproduction_comparison.csv`.
- B's **0% condition exactly matched A's main full-training smoke baseline**
  for all five datasets: identical memberships and 12,355 identical probabilities.
  See `runs/reproduction_smoke/a_baseline_comparison.csv`.
  This verifies alignment; it is not independent replication of A's evidence.
- The **test-only sensitivity path passed 21 real-model Titanic smoke fits**.
  Training had zero additional masked cells, test masks matched the main scope,
  memberships were identical, and 0% probabilities matched exactly.
  See `scope_verification.json` and `runs/scope_sensitivity_smoke/titanic/`.
- Saved input hashes were checked during reanalysis. The Titanic figure was
  visually inspected; legends were moved outside the data panels. Every final
  reanalysis writes `analysis_manifest.json` with input configuration, analysis
  code/version and derived-file hashes, separately from fitting provenance.

## Full-design audit, without model fitting

`audit_b.py` audited all **15 dataset/split combinations and 585 planned
split/sample/mask-level conditions**. Every revised B holdout matched the saved
A audit exactly on row IDs, labels and dependency groups. Train/test group
overlap was zero in all 15 splits. Each condition would be evaluated by seven
models, giving 4,095 full main-study fits.

The audit saved:

- `audit/dataset_manifest.csv`: input hashes, features and eligibility profiles.
- `audit/full_design_splits.csv`: class counts, group counts, membership hashes,
  and A/B correspondence.
- `audit/full_design_mask_counts.csv`: training class counts and the original,
  artificial and total missing counts/mask hashes at every planned condition.
- `audit/*_test_*.csv`: actual full-design test memberships.

All missingness levels/models reuse a split's test observations; sample and mask
repetitions do not add independent evaluation units. A and B also share these
holdouts. Titanic and retail use group-based evaluation/bootstrap units, with
the residual dependence limitations explained in the README.

## Environment and scope of reproduction

Python 3.12.10 on Windows; `requirements-lock.txt` is copied unchanged from A's
verified environment lock. No additional dependency was introduced.
`.venv-a-repro` was created in the preceding A task with system site packages
disabled and installed from that lock. B reused it rather than claiming a new
installation occurred during this task. B also ran in the original `.venv`;
recorded package versions matched. Existing cached public v2 weights were used,
with checkpoint hashes recorded. Network weight acquisition was not retested.

The first B smoke bundles used ordinary CSV predictions. The second used gzip
CSV storage; exact probability reproduction verifies that change did not alter
model results. Later graph-layout/analysis-provenance refinements were verified
through reanalysis and integrity tests, not attributed retroactively to fitting
code. Smoke timings may include contention from concurrent verification work;
they are not scientific compute comparisons.

## Not yet established

The **4,095-fit full main benchmark has not been run**, nor has the full
test-only sensitivity study. The audit verifies feasibility/design, and the
smoke runs verify execution/reproduction. Neither substitutes for full results.
Smoke Olist has only one positive and retail three positive lines; their
conditional bootstrap intervals can correctly be withheld by the guard against
too many single-class resamples.

No full-study ranking, practically supported superiority claim, native missing-
value comparison, clinical validity, future-cancellation forecasting result,
or explanatory research finding is claimed. MCAR deletion, limited datasets,
predefined fixed pipelines and imperfect independence remain limitations.
Full runs, scrutiny of uncertainty and failures, related work, and an honest
interpretation are still needed for a strong research submission.
