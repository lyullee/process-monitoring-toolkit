# User guide

This guide takes a monitoring problem from signal definition to a reproducible model and a stateful alarm. The numbers in examples illustrate software configuration; they are not approved limits for a hydrogen installation or another plant.

## 1. Define the decision before choosing a model

Write down the equipment, intended sampling interval, observed operating modes, available measurements and the action an operator would take after an alarm. Then choose the decision being studied:

| Decision | Suitable evidence | Typical output |
|---|---|---|
| Is this measurement usable? | Quality flag, timestamp, sensor range and acquisition diagnostics | Validity and a quality reason |
| Does this operation differ from the normal reference? | Representative, externally justified normal data | Anomaly score and threshold comparison |
| Does this resemble a known fault? | Normal/fault examples with trustworthy labels | Learned fault probability or class |
| Does an accounting/model relationship fail to close? | Explicit physical model, boundaries, units and uncertainty | Physical residual |
| What could explain the deviation? | Monitoring evidence plus engineering context | Candidate explanation for investigation |

These decisions can be combined, but their meanings remain separate. For example, a frozen pressure sensor can produce a low statistical score while still failing an acquisition-quality check. A high pressure residual can arise from a changed boundary condition, sensor bias or a model mismatch; it does not prove a leak.

## 2. Inventory the signals

For every channel record its source tag, canonical meaning, physical quantity, unit, sensor location, absolute/gauge pressure basis, timestamp clock, sampling interval and validity convention. For simulated signals also record which states are observable in the intended installation. Internal solver states may be useful analysis targets but are not automatically instrument readings.

Keep commanded or measured operating context, such as valve state or compressor mode, outside the numerical feature matrix unless the study explicitly models it as a measured feature. Fault-injection schedules, a scenario-active flag and future maintenance outcomes are labels or analysis metadata. They are not legitimate inputs to a blind detector.

The `SignalBatch` constructor copies numerical arrays and makes them read-only. Its clock must be finite and strictly increasing. Reordered or duplicate rows are rejected rather than silently sorted. Independent runs need explicit episode identities; operating modes can be supplied separately. Refer to [API.md](API.md) for the exact shape contract.

## 3. Load a declared CSV schema

An example layout is:

```text
time_s,run_id,operating_mode,PT,TT,FT,fault_label
0,run01,charging,1000000,290,0.01,0
1,run01,charging,1001000,290.1,0.01,0
```

Use explicit channel selection:

```python
from process_monitoring.datasets import load_csv

options = dict(
    channels=["PT", "TT", "FT"],
    time_column="time_s",
    units=["Pa", "K", "kg/s"],
    episode_column="run_id",
    mode_column="operating_mode",
    origin="historian_measured",
)
dataset = load_csv("signals.csv", label_column="fault_label", **options)
batch, labels = dataset.batch, dataset.labels
```

The loader rejects selecting the configured label, time, episode or mode columns as measurement features. It preserves numerical missingness as invalid data. The application must resolve the original clock meaning, pressure basis and actual tag semantics before loading; a column named `PT` does not establish those facts.

When a historian uses wall-clock strings, convert them under a documented timezone policy and retain the original timestamp mapping. Do not use the development machine's timezone to fill an unknown source timezone. Separate experiment runs with local clocks must be mapped to a strictly increasing batch clock while preserving their episode IDs.

## 4. Freeze training, calibration and test partitions

Partition before constructing overlapping windows. Training estimates the reference and preprocessing; calibration sets an operating threshold; test data assesses the frozen configuration. Overlapping windows from one experiment must not appear on both sides of a split.

For an ordered continuous study:

```python
from process_monitoring.evaluation import chronological_split

training, calibration, testing = chronological_split(
    batch, train_fraction=0.5, calibration_fraction=0.2, gap_rows=24
)
```

This helper partitions rows. It does not determine which rows are physically normal, propagate a parallel label vector for the caller, or establish independence between neighboring assets. Use an aligned index policy when labels are needed. For independent experiments, use `episode_split` with disjoint episode-ID sets instead of randomly splitting individual windows.

Normal-reference training requires justified healthy reference data. Prefer three explicitly prepared files, such as `normal_training.csv`, `normal_calibration.csv` and `operation.csv`, when the normality selection is already established. If a time block contains faults, do not pass the full block to a novelty model merely because it is called training. Preserve the selection rule and raw-row identities in the experiment manifest.

Inspecting test results and then changing a method converts that test set into development evidence. Reserve new confirmation data before making a scientific performance claim.

## 5. Select a method

Start from the smallest model that expresses the engineering question. A useful initial comparison is robust Z, PCA and Isolation Forest; add supervised trees when labels exist. For ordered dynamics compare lag ridge or dynamic PCA before increasing neural complexity. Use explicit physical residuals where the measurement/model relationship is better established than a purely statistical reference.

The [module catalog](MODULE_CATALOG.md) lists all 72 detector names. Two configurations use engineering settings without statistical fitting; 62 estimate normal references; eight require labeled fitting. Methods that estimate a mean, covariance, empirical distribution or seasonal template still learn from data. Loading an already fitted artifact allows inference without retraining, provided its channel and representation contract still applies.

## 6. Configure engineering rules

```python
from process_monitoring import Monitor, create_detector

rules = Monitor(
    create_detector("bounds", lower=[0, 200, 0], upper=[2e6, 350, 0.1]),
    normalize=False,
    threshold=0.0,
).fit(training)
result = rules.score(testing)
```

The score expresses limit exceedance. Fitting a rule monitor validates the input/feature dimensions rather than deriving approved plant limits. Keep rules in physical units and disable statistical normalization. If window summaries are used, limits apply to those summaries, not automatically to the raw sensor values.

`fuzzy_rules` accepts weighted trapezoidal memberships, for example `rules=[{"column": 0, "points": [a, b, c, d], "weight": 1.0}]`. Define what high membership means in your rule design and set a compatible alarm threshold. Membership is not a calibrated fault probability.

## 7. Fit a normal reference and calibrate independently

```python
from process_monitoring import WindowFeatures

monitor = Monitor(
    create_detector("pca", n_components=0.9, statistic="combined"),
    WindowFeatures(
        window=12,
        statistics=("mean", "std", "slope"),
        max_gap_s=2.0,
    ),
)
monitor.fit(training)
monitor.calibrate(calibration, false_alarm_fraction=0.01)
result = monitor.score(testing)
```

For learned matrix models, the default scaler is fitted only on usable training features. Threshold calibration does not refit that scaler or the detector. A learned model needs a finite explicit or calibrated threshold before `score` can make alarm decisions. Refitting invalidates an automatically estimated threshold.

`false_alarm_fraction` sets an empirical upper-quantile target on calibration scores. It does not control the future rate under mode drift, serial dependence, source contamination or a tiny calibration set. The hydraulic benchmark illustrates the problem: only four normal calibration cycles are available under its initial split, so precise tail estimation is impossible.

Interpret validity explicitly:

```python
usable = result.valid
alarm_rows = usable & result.alarms
unknown_rows = ~usable
exportable = result.to_dict()
```

Unknown entries use NaN in Python and JSON null after export. `alarms=False` with `valid=False` is an abstention. It is not a healthy observation and must not increase a claimed normal exposure duration.

## 8. Fit a labeled classifier

```python
classifier = Monitor(
    create_detector("random_forest", n_estimators=200, random_state=7)
)
classifier.fit(labeled_training_batch, aligned_training_labels)
classifier.calibrate(normal_calibration_batch, false_alarm_fraction=0.01)
classified = classifier.score(testing)
```

The named variables in this example must be prepared independently. The labels supplied to fitting align with original training rows; the pipeline selects the corresponding labels for usable features. They must contain the declared normal class and at least one fault class. The standard classifier score is `1 - P(normal)`. It can be used for a binary alarm even when fitting multiple fault classes. The underlying classifier adapter also exposes `predict_faults` for a compatible feature matrix; it is not a pipeline-level raw-batch class export.

Evaluate class imbalance, label quality and probability calibration separately. A high overall accuracy on a mostly normal manufacturing dataset can coexist with poor fault recall. The initial SECOM results demonstrate why weak results must be retained instead of hidden behind successful execution.

## 9. Use temporal, graph and spatial models

Temporal detector names consume raw ordered batches. Their own `window` controls history; a separate matrix `WindowFeatures` object does not transform those raw sequences.

```python
temporal = Monitor(
    create_detector("lstm", window=24, hidden=32, epochs=30, seed=7, max_gap_s=2)
)
temporal.fit(training).calibrate(calibration)
```

Forecast models withhold the last row of each complete window from the prediction input. They output the error for that last observation. A window reconstruction model sees its complete historical window and outputs only its endpoint reconstruction error. Both operate causally at that endpoint; neither should assign a retrospective alarm to every row in the window.

Graph predictors require a nonnegative adjacency matrix matching channel order. Construct it from a documented engineering or data-estimation procedure. For example, `adjacency=[[1,1,0],[1,1,1],[0,1,1]]` is a software topology example, not an inferred process causal graph. `conv_lstm` additionally requires `spatial_shape=(height, width)` with a matching channel count and layout. Arbitrary tag order is not a validated spatial grid.

ARIMA and seasonal phase references require one uninterrupted training episode/mode. Known phase conventions and a valid sampling model are prerequisites. A batch containing a declared gap is not automatically resampled into a regular series.

## 10. Separate normal operating modes

```python
from process_monitoring import ModeMonitor

by_mode = ModeMonitor(
    lambda: Monitor(create_detector("pca", n_components=0.9))
)
by_mode.fit(normal_training_with_modes)
by_mode.calibrate(normal_calibration_with_modes)
mode_result = by_mode.score(operation_with_modes)
```

Each observed mode gets an independent fitted monitor. The wrapper preserves interrupted runs when extracting a mode so that disjoint occurrences are not concatenated into a fictional continuous history. An unseen mode abstains. Wrapper scores are margins above each mode's own threshold and use zero as the common threshold; they are not comparable raw model probabilities.

Ensure every fitted mode has enough separate calibration data. A frequent mode cannot supply the calibration evidence for a rare or newly observed mode.

## 11. Stream observations

```python
from process_monitoring import StreamingMonitor

stream = StreamingMonitor(monitor, max_gap_s=2.0)
row_result = stream.update(
    time_s=100.0,
    values=[1.2e6, 293.0, 0.01],
    episode="run02",
    mode="charging",
    origin="historian_measured",
)
```

Use a monitor fitted on channels with the same meaning, order and units as these values. Each independent equipment stream needs its own `StreamingMonitor`. The object retains bounded context and mutable per-stream state; sharing one instance concurrently across unrelated sources corrupts that state.

Warmup, invalid measurements, episode/mode transitions and excessive declared gaps interrupt histories. A quality mask must have exactly one entry per channel. Clock reversal or duplicate source time is rejected. Supported sequential statistics use stream-local accumulators or filters; learned model weights remain frozen during scoring.

## 12. Apply an alarm policy

```python
from process_monitoring.events import AlarmPolicy

policy = AlarmPolicy(
    trigger=monitor.threshold,
    reset=0.8 * monitor.threshold,
    persistence_s=2.0,
    recovery_s=3.0,
    max_gap_s=2.0,
    latch=False,
)
```

This illustrative reset ratio is suitable only when the score and threshold interpretation support it; negative or margin scores need an explicitly chosen reset value. Feed `time_s`, a finite score and validity to `policy.update`. If a streaming result's score is null, supply a numerical NaN together with `valid=False`.

Persistence and recovery use observed elapsed time, not row counts. Invalid observations return `UNKNOWN` and do not prove normal recovery. Hysteresis uses separate trigger and reset thresholds. Latching additionally requires an explicit reset request before a recovered alarm clears. The policy returns monitoring state; it does not actuate equipment or implement an independent safety system.

## 13. Add physics without hiding assumptions

```python
from process_monitoring.thermo import CoolPropFeatures, mass_inventory_residual

properties = CoolPropFeatures(fluid="Hydrogen", backend="HEOS")
state = properties.state(pressure_pa=2e6, temperature_k=293.15)
mass_estimate_kg = state.density_kg_m3 * known_volume_m3

residual_kg = mass_inventory_residual(
    time_s, estimated_mass_kg, total_inflow_kg_s, total_outflow_kg_s
)
```

The latter variables represent explicitly prepared aligned measurements and boundaries. Include every relevant flow path and the actual control volume. The mass residual is an interval mass-balance closure in kilograms, available after the interval endpoint. Its first entry is undefined. Energy closure adds transported enthalpy, heat and shaft work under the documented sign convention.

Use independent state pairs around saturation and retain property failures as invalid data instead of quietly substituting a phase. `transform(..., on_error="mask")` supports explicit masking. Quantify measurement/model uncertainty before interpreting a small closure error as a physical fault.

## 14. Update and save models

`incremental_pca` and `sgd_one_class_svm` support `partial_fit(batch, normal_confirmed=True)` after initial fitting. Confirmation must come from external evidence, not simply the absence of an alarm from the same model. Updates retain the initial scaler and invalidate calibration. Recalibrate on independent normal data afterward.

Autoencoders with `warm_start=True` preserve the original scale and existing weights for further optimization in the same feature space. A new asset still needs held-out transfer evaluation. Matching array dimensions alone does not establish matching sensor semantics.

```python
monitor.save("artifacts/monitor.pkl")
restored = Monitor.load("artifacts/monitor.pkl")
```

Saving writes a recipe sidecar with configuration, channel/unit contract, environment and a model-file hash. Keep dataset hashes and selection records in your experiment manifest as well. Python deserialization can execute code: load only artifacts from trusted origins. A hash checks consistency with a trusted sidecar; it does not authenticate an untrusted publisher.

## 15. Use JSON configuration and the CLI

```json
{
  "schema": "process-monitoring.monitor.v1",
  "detector": "pca",
  "parameters": {"n_components": 0.9, "statistic": "combined"},
  "features": {"window": 12, "statistics": ["mean", "std"], "max_gap_s": 2},
  "normalize": true
}
```

Unknown top-level fields are rejected. This configuration creates objects; it contains no evaluated Python expression. For a labeled classifier, the Python API gives finer control over filtering normal calibration rows.

```bash
process-monitor fit --config examples/robust_monitor.json --train normal_training.csv --calibration normal_calibration.csv --time-column time_s --channels PT TT FT --units Pa K kg/s --out artifacts/monitor.pkl
process-monitor score --model artifacts/monitor.pkl --input operation.csv --time-column time_s --channels PT TT FT --units Pa K kg/s --out artifacts/result.json
```

## 16. Diagnose common problems

| Symptom | Inspect | Avoid |
|---|---|---|
| No usable training windows | Window length, invalid channels, episode/mode boundaries and maximum gap | Disabling quality checks merely to obtain a score |
| Changed channel/unit error | The saved channel order, units and adapter mapping | Reordering an array without updating the physical contract |
| Excessive alarms | Unseen modes, missing reference coverage, scaling, uncertainty and calibration sample size | Tuning on the final test labels |
| Very few alarms on faults | Label quality, failure observability, contamination and imbalanced model behavior | Reporting only overall accuracy |
| Empirical library inference is slow | Reference size and one-query causal adapter cost | Substituting transductive batch timing for live timing |
| Neural results vary | Seed, versions, CPU/GPU backend, epochs and data order | Claiming optimizer convergence from a short smoke run |
| Residuals have unexplained offsets | Pressure basis, boundary terms, sensor placement and phase assumptions | Assigning every residual to a leak |
| Unknown mode or missing calibration | Per-mode fit/calibration coverage | Treating an abstention as normal operation |

For exact metrics, partition recipes and evidence limits, continue with [VALIDATION.md](VALIDATION.md). For implementation changes, use the [developer handbook](DEVELOPER_HANDBOOK.md).
