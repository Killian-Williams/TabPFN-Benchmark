> **Dataset revision — 2026-11-09:** Active datasets now use Resort Hotel only (`hotel_bookings.csv`) and online shoppers (`online_shoppers_intention.csv`), both with primary metric `log_loss`. Online Retail II is retired. Historical results and counts below describe the previous data revision and are not new evidence. See [DATASET_UPDATE.md](DATASET_UPDATE.md) for the current protocol and validation.

# Experiment B: robustness to missing predictor values

**Question:** Under the same fixed classifier configurations and evaluation
populations as revised Experiment A, how does additional feature missingness
change predictive performance, and does TabPFN retain an advantage?

This is an exploratory extension informed by the ASSESSMENT chat and previously
inspected results. It does not require TabPFN to win. A research rating depends
on completed evidence and interpretation, not just implementation quality.

## Start here

- `benchmark_b.py` is the canonical runner for all five datasets.
- `EXPERIMENT_STATUS.md` distinguishes verified checks from unrun research.
- New graphs are `runs/<run>/<dataset>/missingness_performance.png` and `.svg`.
- `runs/verification_smoke/` contains the initial execution checks;
  `runs/reproduction_smoke/` contains the final compressed-output verification.
  Both are **smoke evidence, not completed research benchmarks**.
- The five original main entry points now invoke this runner. Their legacy
  helper functions remain for existing tests; hotel no longer imports missing
  `hotel_common`. Legacy McNemar and Olist `orders_test` scripts remain historical.
- The 58 original files are preserved in
  `exploratory_baseline_2026-11-04.zip`, with `baseline_manifest.csv` hashes.
  Existing adjacent results/graphs have not been replaced. Old generating code
  versions remain unknown where they were not originally recorded.

## What stays controlled

The runner deliberately imports the verified helpers in
`../experiment A/benchmark_a.py`. Keep both experiment directories together.
Experiment A source files and outputs are not modified by B. Run configurations
record the hashes of both source trees, data, model settings, package versions
and the TabPFN checkpoint. Future changes to shared A helpers require renewed
baseline verification; they must not silently be treated as the same protocol.

| Dataset | Positive target | Primary metric | Holdout unit |
|---|---|---|---|
| Titanic | Survived | Log loss | Inferred ticket/family connected components |
| Breast cancer | Malignant | Log loss | Diagnostic record |
| Olist | Canceled among canceled/delivered orders | Average precision | Order |
| Retail | Recorded cancellation transaction | Average precision | Invoice-disjoint; metrics weighted by lines |
| Hotel | Recorded cancellation | Log loss | Deduplicated booking |

Log loss is lower-better; average precision (AP) is higher-better. Supporting
metrics include ROC-AUC, balanced accuracy, accuracy, class-1 precision/recall,
specificity and confusion counts. Undefined precision is flagged. Threshold is
fixed at `>=0.5`; no calibration, class weighting, tuning or threshold search.

Use A's three split seeds (42, 43, 44), three training sample seeds
(101, 102, 103), full 20% evaluation pools, and capped 2,000-row training pools
(all available training rows on the small datasets). B fixes the training size
at A's 100% condition. Unlike A, B varies missingness, not sample size.
All models share exactly the same training/test rows within a split/sample run.
Original A/B exploratory splits differ from this revised protocol.

The seven pipelines retain A's fixed settings: TabPFN public v2 with one CPU
estimator, logistic regression, random forest, XGBoost, LightGBM, CatBoost, and
dummy prior. Algorithm seed stays 42. Fresh imputation and encoding fit only
on each masked training set. Empty features are retained. Numeric values are
median-imputed and categories mode-imputed; logistic regression uses scaling
and one-hot encoding, while the established other pipelines use ordinal
encoding with TabPFN's category indices supplied. This evaluates **imputed
pipelines**, not each algorithm's native missing-value handling or best tuning.

## Missingness protocol

Main scope is `--scope both`: mask predictor cells in training AND testing.
The rates are **0%, 5%, 10%, 20%, 30% of originally observed feature cells**.
These are neither row-removal rates nor the final total missingness percentage.
Existing missing cells remain missing and are not sampled again. Labels, IDs,
dependency-group keys and split membership never enter the masking operation.
Calendar components count as separate cells.

For each split/sample, use mask seeds 201, 202 and 203. A seeded permutation of
observed cells defines nested prefixes of length `floor(observed * rate / 100)`.
Every model receives the exact same masked frames. Masks are MCAR (uniform
selection independent of outcomes), with exact counts and no replacement.
Separate random streams define train and test masks:

- Training: NumPy `SeedSequence([mask_seed, split_seed, sample_seed, 0])`.
- Testing: `SeedSequence([mask_seed, split_seed, 1])`.

The test mask stays fixed across training samples for a given split/mask seed.
The saved `.npz` files contain complete permutations of flattened, row-major
observed-cell positions. To reconstruct a mask, use the membership's recorded
row order and `configuration.json` feature order, then take the relevant prefix.
`mask_manifest.csv` records original, added and total missing counts and hashes
of selected positions. The bundle hashes cover both predictions and mask files.

**0% is fitted once per split/sample**, with mask seed `-1` meaning no added
masking. It is not replicated three times and counted as new evidence. Zero
percent preserves original feature values, missingness and dtypes. Its output
must match A's main 100% configuration under the same environment and samples.
This shared baseline is a consistency check, not an independent replication.

## Effects and uncertainty

`degradation_by_run.csv` pairs every stressed score with that model's own 0%
score on the same split/sample. Positive degradation means harm:

- Log loss: stressed minus baseline.
- AP: baseline minus stressed.

The graph shows primary performance, paired degradation, and performance versus
compute. Error bars are **sample SD across available runs, not confidence
intervals**. Baseline points have nine full-run fits per model; nonzero levels
have 27 (three masks per split/sample). They remain dependent evaluations.
`mask_variability.csv` describes mask sensitivity with split/sample fixed.
`training_sample_variability.csv` first averages masks, then describes training
sample variation within each split. Changing splits affects both train and test.

Inference is fixed in advance at **30% additional missingness, first configured
split/sample/mask** (defaults 42/101/201), without picking a favorable seed.

1. `paired_comparisons.csv`: TabPFN versus six baselines at 30%. Positive effects
   favor TabPFN. The operational practical threshold is **0.01 absolute** in
   the primary metric; this is a provisional research rule, not a clinical or
   commercial utility threshold. An advantage is supported only when the
   adjusted lower interval bound exceeds that threshold.
2. `paired_degradation.csv`: each of seven models' 0%-to-30% degradation, with
   positive effects meaning harm. This is a separate, predefined comparison family.

Use paired whole-group bootstrap resampling: Titanic components or retail
invoices, and records for other tasks. All rows in a sampled group receive the
same multiplicity. The two fitted predictions stay paired on identical rows,
labels and groups. Default 2,000 draws, fixed bootstrap seed 20261104, percentile
95% intervals and approximate Bonferroni-adjusted intervals within each family
(six between-model comparisons or seven degradation comparisons).

These are approximate fixed-prediction intervals, conditional on the chosen
training sample, fitted models and mask. They do NOT include retraining or mask
generation uncertainty. Those sources are described separately by repeated-run
variability. Two-class resample counts are reported; if over 5% of draws lose a
class, intervals are withheld. Rare positive groups and bootstrap tail Monte
Carlo error can still make intervals unstable. Cached metric calculations are
shared with A and tested against scikit-learn.

No global adjustment covers all datasets, scopes, conditions and seeds. Do not
pool repeated predictions into a larger independent sample or McNemar table.
Legacy McNemar results concern accuracy and remain separate from these analyses.

## Focused sensitivity investigation

`--scope test-only` leaves training at its original missingness and adds only
test-time masking. It shares data, seeds, model settings and exact test masks
with the main scope. This asks whether apparent robustness depends on also
exposing training to missing features. It does not investigate native missing
support, MAR/MNAR mechanisms, or realistic feature-specific failure processes.
Report both scopes if run; do not select the better-looking scope after inspection.
The full sensitivity study remains separate from the main benchmark.

## Run and reproduce (PowerShell from the TabPFN project root)

Python 3.12.10 was used. The isolated `.venv-a-repro` created during A verification
can be reused because B adds no packages. For a new environment:

```powershell
python -m venv .venv-b-repro
.\.venv-b-repro\Scripts\python.exe -m pip install -r "experiment B\requirements-lock.txt"
```

Using the existing verified environment:

```powershell
.\.venv-a-repro\Scripts\python.exe "experiment B\test_benchmark_b.py"
.\.venv-a-repro\Scripts\python.exe "experiment B\audit_b.py"
.\.venv-a-repro\Scripts\python.exe "experiment B\benchmark_b.py" --smoke --bootstrap 100 --output "experiment B\runs\my_smoke"
.\.venv-a-repro\Scripts\python.exe "experiment B\benchmark_b.py" --run --output "experiment B\runs\full_main"
.\.venv-a-repro\Scripts\python.exe "experiment B\benchmark_b.py" --run --scope test-only --output "experiment B\runs\full_test_only"
.\.venv-a-repro\Scripts\python.exe "experiment B\benchmark_b.py" --analyze "experiment B\runs\full_main\titanic"
.\.venv-a-repro\Scripts\python.exe "experiment B\verify_runs.py" "experiment A\runs\clean_environment_smoke" "experiment B\runs\my_smoke" --against-a
.\.venv-a-repro\Scripts\python.exe "experiment B\verify_runs.py" "experiment B\runs\verification_smoke" "experiment B\runs\reproduction_smoke"
```

The full main design is **4,095 fresh fits**: five datasets × three splits ×
three training samples × seven models × (one baseline + four levels × three
mask seeds). A full additional scope adds another 4,095 fits. Large holdouts
make this computationally substantial, especially retail; no full-run runtime
has been measured. Smoke uses one split/sample, training capped at 100, the
same bounded group-selected holdout as A smoke, and 0/30% with two mask seeds:
**105 fits**. Smoke is an execution check, never final research evidence.

One CPU thread per library and 512-row prediction batches are used. TabPFN's
large-CPU-data permission is enabled while its pretraining limits remain in
force; settings are restored afterward. Fit/predict timings include pipeline
preprocessing, but exclude mask creation, cloning, hashing, metrics, compression,
analysis and plotting. First-fit weight loading/download can affect fit time.
These are fit-plus-predict times, not whole-program runtime, memory/energy
measurements or hardware-scalability evidence. Smoke timings may be affected
by concurrently running verification tasks and should not support compute claims.

New dataset directories must not already exist. Failures are saved and block
success-shaped summaries/graphs; failed or interrupted runs remain incomplete.
There is no silent seed replacement or overwrite/resume. Raw predictions use
`predictions.csv.gz` to control storage and are analyzed in chunks. Older initial
smoke bundles retain `predictions.csv`; readers support both via the configuration.
Pandas reads `.csv.gz` directly; the gzip file also contains an ordinary CSV that
can be decompressed for manual inspection. Full runs still require substantial
storage. `--analyze` checks input hashes and never fits models or reads source data.

## Outputs and limits

Each run bundle contains `configuration.json`, `results.csv`, `failures.csv`,
`membership.csv`, `mask_manifest.csv`, `masks/*.npz`, saved predictions,
`summary.csv`, the paired comparison/degradation tables, variability tables and
`missingness_performance.png/.svg`. Each reanalysis also records its code,
versions, input configuration hash and derived-file hashes in
`analysis_manifest.json`. Source datasets are read unchanged from
`data/`; their versions are identified by recorded hashes. Input acquisition
and permission to redistribute datasets/weights remain the user's responsibility.

Only five binary tabular tasks are evaluated. Repeated observations are not
independent datasets. Titanic groups are imperfect proxies; retail customers
and products recur; hotel lacks verified booking-time snapshots and guest IDs;
Olist conditions on canceled/delivered outcomes and uses limited features;
breast-cancer records do not establish clinical validation. MCAR cell deletion
does not represent every missing-data process. Test-only masking still retains
the original missingness in training. Results support bounded comparisons of
these fixed pipelines, not universal superiority or deployment readiness.

Code and documentation were revised with Codex assistance. The final research
submission still needs full runs, review of uncertainty/failures, related work,
and an honest interpretation, including null or unfavorable results.

Method references: [scikit-learn leakage prevention](https://scikit-learn.org/stable/common_pitfalls)
and [SciPy paired bootstrap documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html).
