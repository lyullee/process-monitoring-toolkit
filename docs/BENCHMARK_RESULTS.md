# Exploratory benchmark results

The final campaign records 31 runs, of which 31 completed execution. This document is generated from `research/benchmarks/results.json`; exact configuration, environment, source/script/split hashes, thresholds and elapsed times remain in that record.

## Reading the comparison

Compare methods within a declared task and recipe. Different datasets, label prevalence, representations, context durations and training regimes do not support a universal leaderboard. A successful fit/score run is an execution result; it is not evidence of useful detection by itself.

Hydraulic data contains very few fully nominal cycles and an extremely high fault prevalence in this recipe. AI4I is synthetic. MetroPT-3 uses broad maintenance-report intervals and proxy negatives. Gas-turbine and water-treatment files have no fault ground truth. SECOM has substantial missingness and weak initial detection results.

## All final runs

| Dataset | Detector | Status | Evaluated rows | ROC-AUC | Average precision | Point F1 | Unlabeled alarm fraction |
|---|---|---|---:|---:|---:|---:|---:|
| hydraulic | `robust_z` | executed | 441 | 0.9116 | 0.9991 | 0.9145 | — |
| hydraulic | `pca` | executed | 441 | 0.9994 | 1.0000 | 0.9977 | — |
| hydraulic | `isolation_forest` | executed | 441 | 0.9897 | 0.9999 | 0.9954 | — |
| hydraulic | `hbos` | executed | 441 | 0.9514 | 0.9995 | 0.9977 | — |
| hydraulic | `ecod` | executed | 441 | 0.9805 | 0.9998 | 0.9545 | — |
| hydraulic | `copod` | executed | 441 | 1.0000 | 1.0000 | 0.9873 | — |
| hydraulic | `random_forest` | executed | 441 | 1.0000 | 1.0000 | 0.9977 | — |
| hydraulic | `xgboost` | executed | 441 | 0.9989 | 1.0000 | 0.9977 | — |
| ai4i | `robust_z` | executed | 2000 | 0.8713 | 0.1006 | 0.1463 | — |
| ai4i | `pca` | executed | 2000 | 0.8595 | 0.1883 | 0.2913 | — |
| ai4i | `isolation_forest` | executed | 2000 | 0.9086 | 0.1543 | 0.2439 | — |
| ai4i | `hbos` | executed | 2000 | 0.8514 | 0.1035 | 0.1519 | — |
| ai4i | `ecod` | executed | 2000 | 0.9300 | 0.2705 | 0.2743 | — |
| ai4i | `copod` | executed | 2000 | 0.9295 | 0.1814 | 0.2529 | — |
| ai4i | `random_forest` | executed | 2000 | 0.9466 | 0.6067 | 0.4138 | — |
| metropt3 | `robust_z` | executed | 17449 | 0.8283 | 0.0788 | 0.0920 | — |
| metropt3 | `pca` | executed | 17449 | 0.9901 | 0.5837 | 0.7351 | — |
| metropt3 | `isolation_forest` | executed | 17449 | 0.9862 | 0.5647 | 0.5792 | — |
| metropt3 | `hbos` | executed | 17449 | 0.9399 | 0.3024 | 0.1818 | — |
| metropt3 | `ecod` | executed | 17449 | 0.9818 | 0.6168 | 0.4336 | — |
| metropt3 | `copod` | executed | 17449 | 0.9864 | 0.5554 | 0.6616 | — |
| metropt3 | `lag_ridge` | executed | 17854 | 0.9821 | 0.5250 | 0.6891 | — |
| metropt3 | `autoencoder` | executed | 17449 | 0.9883 | 0.5716 | 0.6818 | — |
| gas_turbine | `robust_z` | executed | 7347 | — | — | — | 0.0612 |
| gas_turbine | `pca` | executed | 7347 | — | — | — | 0.1697 |
| gas_turbine | `isolation_forest` | executed | 7347 | — | — | — | 0.1413 |
| water_treatment | `robust_z` | executed | 106 | — | — | — | 0.0755 |
| water_treatment | `pca` | executed | 106 | — | — | — | 0.0566 |
| water_treatment | `isolation_forest` | executed | 106 | — | — | — | 0.0660 |
| secom | `pca` | executed | 314 | 0.3125 | 0.0392 | 0.0387 | — |
| secom | `random_forest` | executed | 314 | 0.5780 | 0.0765 | 0.0606 | — |

## Interpretation and negative findings

A dash means undefined or inapplicable. Unlabeled alarm fraction is an output distribution, not accuracy. Undefined class-dependent metrics are retained as null in JSON rather than replaced with favorable values.

In the recorded compressor experiment, PCA has point F1 about 0.735, lag ridge about 0.689 and the five-epoch Autoencoder about 0.682. These results retain a strong classical baseline; they do not establish an architecture-only effect because representation and context differ. The short neural budget is not a convergence or tuning study.

The SECOM PCA ROC-AUC is about 0.313 and its F1 about 0.039. The recorded random forest reaches ROC-AUC about 0.578 and F1 about 0.061. These are weak outcomes, not a deployable manufacturing classifier. Investigate training coverage, missingness, representation and selection on development data before confirming any replacement on untouched data.

ECOD/COPOD retain at most 512 deterministically selected completed normal feature rows after train-only scaling. Calibration/test rows are still scored. Their reference population differs from other methods and is explicitly recorded. The original full-reference partial campaign was interrupted for CPU cost; an intermediate raw-row reduction broke window continuity and is also preserved. These records document why feature construction precedes reference budgeting.

No single detected point is expanded retrospectively across an entire labeled event. Observable delays and false-alarm exposure retain their clock, quality, episode and annotation limits. Item/cycle ranks are not treated as physical operating hours.

## Reproduce or extend

Acquire the official archives, install the relevant optional extras, and run `python scripts/benchmark.py`, then `python scripts/summarize_research.py`. Preserve the original result and its source identity before an affected change. Predeclare model-selection budgets on development data and reserve fresh confirmation data.

See [verification and metric definitions](VALIDATION.md), [dataset findings](DATA.md), [methods](METHODS.md), and [research continuation](RESEARCH_HANDOFF.md).
