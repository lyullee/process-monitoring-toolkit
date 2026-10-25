# Python API reference

## Data model

`SignalBatch(time_s, values, channels, units=(), valid=None, episodes=None, modes=None, origin="unspecified", metadata={})` is the common input.

| Field | Contract |
|---|---|
| `time_s` | Finite, strictly increasing, one-dimensional seconds in a declared clock |
| `values` | Shape `(samples, channels)`; nonfinite measurements are invalid |
| `channels` | Unique ordered names; the order is part of the fitted model contract |
| `units` | Ordered units; unspecified units prevent physical interpretation and strict SI export |
| `valid` | Exact matrix-shaped Boolean mask, combined with numerical finiteness |
| `episodes` | Independent run/experiment identity; temporal windows cannot cross it |
| `modes` | Observed operating context, kept outside the numeric feature matrix |
| `origin` | Declared provenance such as `historian_measured`, `model_prediction`, or `synthetic` |
| `metadata` | Source, processing and clock notes; copied at construction |

Numeric arrays are copied and made read-only. `batch.subset(indices)` preserves the contract and rejects empty or reordered subsets that invalidate the clock. This object does not guess units, pressure basis, tag meaning, or missing labels.

`DetectionResult` has aligned `time_s`, `scores`, `alarms`, `valid`, a scalar `threshold`, detector identity and metadata. Larger scores mean stronger deviation. Invalid entries have NaN scores in Python and null scores after `to_dict()`. `alarms=False` together with `valid=False` is an abstention, not evidence of normal operation.

## Discovery and construction

```python
from process_monitoring import create_detector, list_detectors
specifications = list_detectors()
detector = create_detector("isolation_forest", n_estimators=200, random_state=7)
```

Each specification declares its family, training regime, required optional extra and temporal input requirement. Registry names select an executable factory. Unknown names and unsupported parameters raise errors. For upstream estimators, constructor options are passed to the named maintained library; preserve its version when reproducing results.

Use `register_detector(DetectorSpec(...), factory)` for a trusted Python extension. A custom matrix detector implements `Detector.fit(x, y=None)` and `Detector.score_samples(x)`. It returns one finite score per query row. It declares whether labels are required. Stateful models must declare `reset_per_segment=True`; a custom live-state adapter is needed if the built-in streaming processor does not recognize the state machine. Do not silently score the full query population if future rows can change prior decisions.

## Monitor lifecycle

| Call | Effect |
|---|---|
| `Monitor(detector, features=None, normalize=None, threshold=None)` | Configure a pipeline; default learned-model scaling is train-only standardization |
| `fit(batch, labels=None)` | Fit numerical preprocessing and model parameters; explicit engineering rules still validate dimensions |
| `calibrate(normal_batch, false_alarm_fraction=0.01)` | Estimate an empirical upper score quantile without refitting the model |
| `score(batch)` | Return aligned scores, validity and threshold comparisons |
| `partial_fit(batch, normal_confirmed=True)` | Update a supported incremental normal-reference model; invalidate its threshold |
| `save(path)` / `Monitor.load(path)` | Write/read a trusted Python model artifact |

Automatic calibration is invalidated by refitting. Direct model parameters supplied by the caller remain the caller's responsibility. A learned model cannot produce alarm decisions until it has a finite explicit or calibrated threshold. Normal-reference methods do not verify the physical normality of the supplied training matrix. Caller-selected training/calibration/test independence is recorded in benchmark manifests and must also be preserved in external applications.

`ModeMonitor(factory)` owns a fitted monitor per explicit observed mode. Its score is the margin from that mode's threshold. A mode without a fitted monitor abstains. Mode changes interrupt windows rather than concatenating disjoint intervals as a continuous trajectory.

## Features and sequences

`WindowFeatures(window=1, statistics=("last",), max_gap_s=None)` supports `last`, `mean`, `std`, `min`, `max`, `rms`, `slope`, `range`, `median`, and `spectral_entropy`. Each row summarizes a window ending at that row. Slope uses actual elapsed seconds. Output names are available through `names(channels)`.

Temporal detector names consume raw `SignalBatch` sequences through `fit_batch` and `score_batch`; their own `window` determines context. A temporal detector does not apply a separate matrix `WindowFeatures` transformation. Incomplete windows, invalid measurements, episode changes and excessive declared gaps abstain. Forecast targets are the last row, while forecast inputs end one row earlier.

`spectral_features`, `time_frequency`, `FeatureSelector`, and `TrainingMedianImputer` are explicit preprocessing components. Train-only median filling is an opt-in for tabular studies, not a declaration that a missing sensor is healthy. `offline_stl` is an exploratory, noncausal decomposition and is intentionally not exposed as a live scoring registry method.

## Representative settings

| Names | Important settings |
|---|---|
| `bounds` | `lower`, `upper`, positive per-feature `scale` |
| `fuzzy_rules` | Rule `column`, ordered trapezoid `points`, `weight`; explicit alarm threshold |
| `robust_z`, `zscore` | `aggregation`, `scale_floor` |
| `ewma`, `cusum` | `alpha` or `allowance`; learned reference center/scale |
| `seasonal` | Integer `period`, explicit query `phase_offset` |
| `distribution_tail` | `distribution`, `tail` |
| `pca` | `n_components`, `statistic` (`spe`, `t2`, `combined`) |
| `kmeans`, `fuzzy_cmeans`, `kmedoids` | Number of clusters; iteration/convergence and reproducible seed |
| `genetic_kmeans`, `genetic_fuzzy_cmeans` | Population, generations, mutation, number of clusters |
| `ard`, `bayesian_ridge`, `ridge_residual` | Explicit `target_column`; remaining columns are predictors |
| `lag_ridge`, `lag_ard`, `lag_bayesian_ridge` | `window`, gap policy; complete causal histories |
| `arima` | `order`, `seasonal_order`, `maxiter`; one contiguous training episode |
| Autoencoders | `hidden`, `latent`, `epochs`, `batch_size`, learning rate, seed; optional warm start |
| `gan` | Latent dimension, training settings, query `latent_steps` |
| `diffusion` | Noise schedule length, query noise levels, training settings |
| Temporal neural models | `window`, `hidden`, `epochs`, `batch_size`, seed, gap limit |
| Graph models | Explicit adjacency matrix matching channel order |
| `conv_lstm` | Explicit `spatial_shape` matching the ordered channel grid |
| `matrix_profile` | Univariate input, window length, maximum number of retained reference windows |

## Streaming

`StreamingMonitor(fitted_monitor, max_gap_s=None).update(time_s, values, valid=None, episode=0, mode=None, origin=...)` returns a compact JSON-compatible result. It keeps a bounded feature/sequence buffer and separate runtime state for supported sequential statistics. Create one instance per independent stream. Do not share one mutable streaming object concurrently between equipment sources.

## Physics

`CoolPropFeatures(fluid="Hydrogen", backend="HEOS")` provides `state(P_abs_Pa, T_K)`, `state_from(input_one, value_one, input_two, value_two)`, and vector `transform`. State input names include P, T, Hmass, Umass, Dmass, Smass and Q. Two-phase states generally require an appropriate independent pair such as P/Q instead of ambiguous saturation P/T values.

`mass_inventory_residual` and `energy_inventory_residual` compare measured inventory increments to trapezoidal boundary integrals. They require complete, independently specified control-volume boundaries. `predicted_measurement_residual` can scale a directly aligned model/observation discrepancy by an explicit uncertainty. These functions do not estimate leak size or cause from a single pressure trace.

## Persistence and evaluation

`AlarmPolicy.update` implements elapsed-time persistence, separate reset threshold, recovery duration and optional latching. `evaluate` reports point metrics, unexpanded event hits, observable detection delays and normal-time false-alarm counts where the clock/labels support them. Labels are 0/1; -1 indicates an unknown label. See [validation](VALIDATION.md) for definitions and limits.
