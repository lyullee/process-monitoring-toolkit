# Architecture and execution semantics

## Design objective

The toolkit separates the scientific meaning of a monitoring experiment from its estimator implementation. A learner is replaceable; the clock, channel identity, quality, training selection and evaluation rules are not incidental details. A model with the correct array shape can still answer the wrong physical question if those contracts are lost.

The central abstraction is a fitted `Monitor`: a configured detector, a feature representation, optional train-only scaling and an independent threshold. Adapters translate external records into `SignalBatch`. Scoring returns `DetectionResult`. Stateful alarm handling, evaluation and downstream explanation consume that result without changing the learned reference.

## Module ownership

| Module | Owns | Deliberately leaves to its caller |
|---|---|---|
| `contracts.py` | Shapes, ordered clock, channel/unit identity, copied arrays, validity and result export | Whether a sensor location, unit declaration or normal label is physically correct |
| `datasets.py` | Official-archive integrity checks, explicit dataset schemas and CSV selection | Site access approval, annotation truth and deployment suitability |
| `adapters.py` | Named source mappings, unit conversion, origin and external payload construction | Solver validation, service authorization and upstream schema lifecycle |
| `features.py` | Completed causal windows, quality/episode/mode/gap boundaries and names | Choice of useful window duration and sampling model |
| `preprocessing.py` | Explicit imputation, selection and spectral/offline analysis utilities | Approval to impute a live sensor or to interpret a noncausal analysis operationally |
| `registry.py` | Discoverable method metadata, optional imports and factories | Automatic hyperparameter optimization or universal method ranking |
| `detectors/` | Reference estimation and higher-is-more-anomalous numerical scores | Independent threshold selection and physical root-cause attribution |
| `pipeline.py` | Fit/calibrate/score lifecycle, scaling, fitted channel contract and mode wrapper | Partition independence, externally confirmed normality and model release approval |
| `streaming.py` | Bounded history and stream-local sequential state | Multi-source concurrency coordination and historian acquisition |
| `thermo.py` | Explicit CoolProp states and aligned physical residual arithmetic | Instrument uncertainty, control-volume completeness and physical qualification |
| `quality.py` | Acquisition-quality candidates and reasons | Declaring every flatline a physical fault |
| `events.py` | Persistence, hysteresis, recovery, latching and unknown state | Equipment actuation or independent protective logic |
| `evaluation.py` | Declared point/event metrics and valid exposure accounting | Label resolution that was never observed |
| `provenance.py` | Environment/source records and inspectable artifact recipes | Authenticating arbitrary untrusted model publishers |
| `config.py`, `cli.py` | Versioned configuration and explicit CSV workflows | Arbitrary code execution from configuration strings |

## Signal contract

A batch is a row-ordered collection of simultaneous channel values. Its clock is finite and strictly increasing. A gap can be represented, but a duplicate or reversed instant is rejected. Numerical arrays are copied and made read-only to prevent a caller from silently altering the fitted reference by mutating its original array.

Validity has the exact measurement-matrix shape. It combines the supplied mask with numerical finiteness; a Boolean mask cannot broadcast from one channel over several channels. Nonfinite measurement values do not become normal zeros. Units and ordered channel names belong to the fitted model contract and are checked again before scoring.

An episode identifies an independent run. A mode identifies observed operating context. They are separate because a single run may change modes repeatedly, and a mode may recur in several runs. Metadata records processing and source notes, but metadata fields are not automatically appended to the numerical features.

The origin declaration distinguishes examples such as `historian_measured`, `model_prediction` and `synthetic`. It is a provenance assertion supplied by the adapter/caller, not a mechanism that certifies actual hardware measurement. External integrations must maintain that assertion honestly.

## Two representations behind one monitor

### Matrix-feature path

For a conventional detector, `WindowFeatures.transform` produces one aligned row per input observation and a usable-row mask. An endpoint row can contain the latest value, mean, standard deviation, slope, RMS or other selected summaries from a completed historical window. A twelve-row window consumes twelve observations, not twelve seconds; its physical duration depends on the clock.

Usable training rows fit the scaler and estimator. Usable scoring rows pass through the frozen scaler and estimator and are mapped back to the original time axis. Warmup and invalid boundaries retain NaN scores rather than disappearing from the output. Stateful row-based detectors are reset between valid segments so that gaps do not silently compress time.

### Raw-sequence path

Temporal models receive the original batch through `fit_batch` and `score_batch`. Their own `window` sets history length. Their architecture-specific normalization is estimated from training data. The matrix-feature scaler is not layered on top of that raw-sequence path.

For prediction, the model receives the earlier rows and predicts the endpoint. For sequence reconstruction, it receives the completed window and reports endpoint reconstruction error. In either case the score belongs to the endpoint's information set. An event evaluator must not move it backward to the first row of that window.

## Fit, calibration and inference lifecycle

```mermaid
stateDiagram-v2
    [*] --> Configured
    Configured --> Fitted: fit(reference)
    Fitted --> Calibrated: calibrate(independent normal batch)
    Calibrated --> Calibrated: score(operation)
    Calibrated --> Fitted: refit or supported incremental update
    Fitted --> Calibrated: recalibrate
```

An explicit finite engineering threshold can make a fitted monitor score-ready without empirical calibration. That exception does not establish that the supplied threshold has an appropriate engineering basis.

`fit` establishes the representation, scaler where applicable, learner and ordered channel/unit contract. `calibrate` estimates an upper quantile from normal calibration scores without refitting. `score` applies frozen parameters and a threshold. It does not update the normal reference using its own unalarmed observations.

Refitting invalidates prior automatic calibration. Supported incremental updates require external normal-data confirmation and also invalidate the threshold. Warm-start Autoencoder fitting preserves the original scale and weights; the new training population still needs a separate recalibration and transfer evaluation.

## Causality and query populations

The required causal invariant is prefix consistency: adding future query rows must not change a score already produced for an earlier row. It is stronger than placing a model called LSTM or Transformer in the pipeline. Features, missingness handling, population statistics and evaluation can each violate it independently.

Some optional empirical/local-density implementations use the query population in their calculations. ECOD/COPOD are therefore invoked with one query at a time. SOD/SOS/LOCI/ROD receive a frozen reference plus one current query. This preserves the tested prefix property at a computational cost. Native batch timing from an upstream library is not the cost of this causal adapter.

The exploratory ECOD/COPOD budget selects at most 512 completed training feature rows after window construction and train-only scaling. Selecting sparse raw rows first would break required histories; the failed attempt and its regression are retained. Test/calibration query rows are not thinned by this reference budget.

## Boundaries and sampling

Completed windows cannot span invalid measurements, independent episodes, observed mode changes or excessive declared gaps. A one-row feature is immediately usable when its values are valid, but cumulative state still resets on the applicable boundaries. Streaming clears its context at the same boundary types.

`max_gap_s=None` means no numerical maximum interval has been imposed by that option. It does not certify regular sampling. Spectral interpretation, phase references and autoregression need additional sampling assumptions. An application should explicitly establish whether its signal is resampled, event-based or regularly observed and preserve the transformation record.

Seasonal references and ARIMA require one uninterrupted usable training episode/mode. Joining independent segments could produce fictitious phase or transition information, so the pipeline rejects that situation instead of fitting a plausible-looking model.

## Modes and streaming state

`ModeMonitor` extracts each observed mode, establishes segment identities for interrupted occurrences and owns an independent fitted/calibrated monitor. Unseen modes remain invalid. Its output score is the signed margin relative to the selected mode's threshold. Subtracting thresholds gives a common alarm comparison at zero, not a universal statistical unit.

`StreamingMonitor` owns the mutable state for one source. It keeps a bounded deque for features or sequences and explicit supported accumulators/filters for sequential statistics. Frozen model parameters can be conceptually shared, but stream history cannot. Concurrent multi-asset applications must create separate stream instances and serialize updates for each source clock.

## Physics as an inspectable feature layer

CoolProp supplies property values for declared fluids, open backends and independent state pairs. The toolkit does not silently choose a gauge/absolute conversion or assume phase validity. Vector evaluation can mask a reported property failure explicitly.

Mass inventory closure compares a measured/estimated inventory increment with the trapezoidal integral of all declared boundary flows. Energy closure includes transported enthalpy, heat and shaft work. A model/measurement residual requires aligned arrays and may use explicitly supplied positive uncertainty scales. These residuals can feed a rule or learned reference, but their physical validity depends on the control volume, clocks, measurement placement and all missing dynamics.

## Integration boundaries

The monitoring library does not own an external simulator's solver, PRISM's qualified release calculation or SAGA's explanation service. It translates explicitly selected records and creates structured requests. It does not make a live service call automatically. A new anomaly can be evidence for an investigation without being an initiating-event frequency or a proven source term.

Source revisions and actual checked object/schema types are recorded in [INTEGRATION.md](INTEGRATION.md). The reviewed station and monitoring runtimes have different SciPy constraints. Cross-process JSON or typed interface boundaries allow each system to retain compatible dependencies instead of forcing an unverified combined installation.

## Evidence and packaging

The source fingerprint covers executable package Python files. Benchmark records additionally preserve their script hash, partitions, configuration, feature settings, fitting/reference sizes, thresholds, environment and failures. Documentation or release tooling changes do not retroactively rewrite a measured model result's source identity.

Raw archives, page evidence, external source snapshots, model files, virtual environments and private outputs remain ignored. Source distributions include original project code, manuals, tests, examples, aggregate research records and required notices. Archive hashes live in a separate sidecar to avoid a self-referential archive hash. See [RELEASE.md](RELEASE.md) for the exact audit boundary.
