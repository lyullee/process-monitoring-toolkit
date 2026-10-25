# Module catalog

The registry exposes 72 named detector configurations. This count includes architecture variants and configurations, not independently invented algorithms.

## Learning requirements

| Regime | Configurations | Required preparation |
|---|---:|---|
| No statistical training | 2 | Engineering bounds or fuzzy rules and explicit thresholds |
| Normal-reference training | 62 | Representative reference data and separate normal calibration data |
| Labeled training | 8 | Normal/fault labels for fitting and separate threshold calibration |

Estimating statistical centers, scales, covariance, empirical distributions or seasonal templates is learning. A trusted, already fitted model supports inference without retraining when its channel, unit and representation contract remains valid.

Feature extraction, quality inspection, spectral/image processing, score ensembles, alarm policies, CoolProp residuals and project adapters are additional components outside this detector count.

## Executable names

The raw-sequence flag identifies the batch-sequence interface. A matrix-interface method such as ARIMA can still require temporal ordering and uninterrupted history; consult its method contract.

| Name | Family | Training | Optional extra | Raw-sequence interface |
|---|---|---|---|---|
| `bounds` | engineering | none | core | no |
| `fuzzy_rules` | engineering | none | core | no |
| `robust_z` | statistics | normal | core | no |
| `zscore` | statistics | normal | core | no |
| `ewma` | statistics | normal | core | no |
| `cusum` | statistics | normal | core | no |
| `gaussian` | statistics | normal | core | no |
| `seasonal` | statistics | normal | core | no |
| `distribution_tail` | statistics | normal | core | no |
| `pca` | classical | normal | core | no |
| `fuzzy_cmeans` | classical | normal | core | no |
| `kmedoids` | classical | normal | core | no |
| `isolation_forest` | classical | normal | core | no |
| `one_class_svm` | classical | normal | core | no |
| `lof` | classical | normal | core | no |
| `knn_distance` | classical | normal | core | no |
| `kmeans` | classical | normal | core | no |
| `gmm` | classical | normal | core | no |
| `ard` | classical | normal | core | no |
| `bayesian_ridge` | classical | normal | core | no |
| `ridge_residual` | classical | normal | core | no |
| `genetic_kmeans` | classical | normal | core | no |
| `genetic_fuzzy_cmeans` | classical | normal | core | no |
| `incremental_pca` | incremental | normal | core | no |
| `sgd_one_class_svm` | incremental | normal | core | no |
| `random_forest` | classification | labeled | core | no |
| `extra_trees` | classification | labeled | core | no |
| `decision_tree` | classification | labeled | core | no |
| `svc` | classification | labeled | core | no |
| `knn_classifier` | classification | labeled | core | no |
| `mlp_classifier` | classification | labeled | core | no |
| `hist_gradient_boosting` | classification | labeled | core | no |
| `ecod` | modern_library | normal | pyod | no |
| `copod` | modern_library | normal | pyod | no |
| `hbos` | modern_library | normal | pyod | no |
| `abod` | modern_library | normal | pyod | no |
| `loda` | modern_library | normal | pyod | no |
| `sod` | modern_library | normal | pyod | no |
| `sos` | modern_library | normal | pyod | no |
| `loci` | modern_library | normal | pyod | no |
| `cblof` | modern_library | normal | pyod | no |
| `feature_bagging` | modern_library | normal | pyod | no |
| `pca_pyod` | modern_library | normal | pyod | no |
| `rod` | modern_library | normal | pyod | no |
| `inne` | modern_library | normal | pyod | no |
| `arima` | forecasting | normal | statistics | no |
| `lag_ridge` | forecasting | normal | core | yes |
| `lag_ard` | forecasting | normal | core | yes |
| `lag_bayesian_ridge` | forecasting | normal | core | yes |
| `autoencoder` | neural | normal | deep | no |
| `sparse_autoencoder` | neural | normal | deep | no |
| `denoising_autoencoder` | neural | normal | deep | no |
| `vae` | neural | normal | deep | no |
| `gan` | neural | normal | deep | no |
| `diffusion` | neural | normal | deep | no |
| `rnn` | temporal_neural | normal | deep | yes |
| `lstm` | temporal_neural | normal | deep | yes |
| `gru` | temporal_neural | normal | deep | yes |
| `cnn` | temporal_neural | normal | deep | yes |
| `tcn` | temporal_neural | normal | deep | yes |
| `transformer` | temporal_neural | normal | deep | yes |
| `cnn_lstm` | temporal_neural | normal | deep | yes |
| `lstm_autoencoder` | temporal_neural | normal | deep | yes |
| `graph_conv` | temporal_neural | normal | deep | yes |
| `graph_attention` | temporal_neural | normal | deep | yes |
| `graphsage` | temporal_neural | normal | deep | yes |
| `conv_lstm` | temporal_neural | normal | deep | yes |
| `matrix_profile` | subsequence | normal | matrix-profile | yes |
| `deep_graph_infomax` | temporal_neural | normal | deep | yes |
| `resnet` | temporal_neural | normal | deep | yes |
| `dynamic_pca` | subspace_temporal | normal | core | yes |
| `xgboost` | classification | labeled | boosting | no |

## Applying the catalog

Start with interpretable rules where physical limits are known. Compare robust statistics, PCA and Isolation Forest for a normal-reference study; add supervised trees only when legitimate fault labels are available. Temporal, graph and spatial models need appropriately ordered histories, meaningful topology or layout, and separate development budgets.

`create_detector(name, **parameters)` constructs a configured implementation; `list_detectors()` returns this metadata programmatically. Unknown names or unsupported parameters raise errors. Optional imports remain lazy so the core environment does not require every family.

See [the user guide](USER_GUIDE.md), [API](API.md), [method definitions](METHODS.md), and [developer extensions](DEVELOPER_HANDBOOK.md). Successful execution is distinct from useful plant-specific discrimination.
