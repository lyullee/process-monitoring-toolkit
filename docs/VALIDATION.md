# Verification and evaluation protocol

## Evidence levels

1. Contract and analytic tests establish data-shape, time, unit, validity, arithmetic and lifecycle behavior.
2. Detector execution tests establish that exposed models fit, score unseen data and preserve tested invariants. Short neural runs test implementation behavior; they do not establish optimizer convergence or competitive detection accuracy.
3. Official-data audits establish that acquired files can be parsed and document actual missingness, sampling and labels.
4. Exploratory benchmarks record dataset-specific discrimination and execution. They do not establish transfer to another plant.
5. Field deployment, protection-system certification and operator benefit require separate studies and are not claimed here.

## Commands

```powershell
.venv\Scripts\python -m pytest -q --junitxml=research/test-results.xml
.venv\Scripts\python scripts/audit_datasets.py
.venv\Scripts\python scripts/check_external_contracts.py
.venv\Scripts\python scripts/benchmark.py
```

Optional model tests require their declared extras. The full recorded environment includes neural, matrix-profile, thermodynamic and image dependencies. A core-only environment legitimately skips optional tests; report that skip count rather than treating it as tested coverage.

## Invariants tested

- Source values are copied; exact validity masks cannot broadcast silently across channels.
- Duplicate/reordered clocks and changed channel or unit contracts are rejected.
- Incomplete, invalid and gap-crossing windows are marked unusable.
- An earlier causal score is unchanged when future query rows are added.
- Temporal windows cannot cross independent experiment boundaries.
- Label and mode columns cannot be included as numeric features by the CSV adapter.
- Fitting and threshold calibration are separate; refitting/incremental updates invalidate earlier automatic calibration.
- Unknown operating modes abstain.
- Streaming state matches batch-prefix semantics for supported statistics and temporal models.
- Persistence requires observed elapsed time and does not treat invalid data as a normal recovery.
- A single detected point is not retrospectively expanded into a complete correctly detected event.
- Explicit pressure basis and units are enforced at the physics/export boundary.
- Closed synthetic mass/energy ledgers have the expected residual; imposed unaccounted loss is visible.
- Neural score calls preserve frozen weights and trusted artifact round trips preserve scores.
- Graph/spatial models require a declared topology/layout; optional libraries return aligned scores.

See the individual tests for the exact mathematical cases and tolerances. Versioned XML and `research/verification_summary.json` provide the current executed counts.

## Metrics

Point precision is TP/(TP+FP); point recall is TP/(TP+FN). F1 combines those values. ROC-AUC and average precision require suitable class presence; an undefined statistic is recorded as null. Accuracy alone is not used as the decision criterion for imbalanced faults.

An event hit requires an actual valid alarm within the labeled interval. Detection delay is the elapsed time from that interval's start to its first alarm. The report does not expand one hit into all points in the event. For report-derived intervals, delay inherits reporting uncertainty and is not a precise physical onset measurement.

False-alarm exposure includes only adjacent, valid, normal-labeled samples in the same episode and within the declared gap allowance. It excludes missing/unknown labels and gaps. A false-alarm event is a contiguous normal-labeled alarm run. Physical hours are not computed for synthetic record ranks or independent experiment indices.

For cycle/manufacturing labels, event-like counts correspond to labeled records/experiments. They are not a continuous-plant event-onset benchmark. Interpretation and label kind accompany every report.

## Exploratory benchmark recipes

| Dataset | Fitting / calibration / test | Main constraint |
|---|---|---|
| Hydraulic | Fixed-seed stratified independent-cycle partitions; novelty fitting/calibration use normal cycles only | Only 21 fully nominal cycles; very few normal calibration/test cycles and high fault prevalence |
| AI4I | Ordered-record 60/20/20; failure flags/identifiers excluded from features | Synthetic; record order is not physical elapsed time |
| MetroPT-3 | February / March / April onward; deterministic stride 60 | Maintenance-report intervals and proxy negatives; downsampling changes detection resolution |
| Gas turbine | Ordered records 60/20/20 | No fault ground truth; only execution/score distribution reported |
| Water treatment | Chronology-preserving 60/20/20 | No distributed class labels; training-only explicit median filling |
| SECOM | Chronology-derived item order 60/20/20 | High-dimensional missing data; training-only normal-reference median filling |

Each run records parameters, feature settings, fit counts, split hashes, thresholds, elapsed execution and failures. Successful execution is distinguished from useful discrimination. A failed run remains in the machine-readable result set. Method selection, tuning or repeated inspection of these results makes them development evidence; reserve fresh confirmation data for a scientific performance claim.

The version 0.1.0 campaign defines 31 runs across six datasets. ECOD/COPOD use at most 512 deterministically, evenly selected completed normal training feature rows to bound reference-query cost; all query rows remain scored. Windows and the train-only scaler are constructed before reference selection. Their reference size differs from other models and must accompany a comparison. Fitting-index and reference-endpoint hashes and actual reference counts identify this choice. The original full-reference partial campaign is retained in `research/benchmarks/interrupted_reference_budget.json`; it was interrupted for CPU cost, not silently discarded. An initial raw-row reduction broke feature-window continuity in two cases; `raw_reference_selection_failure.json` preserves that failure. A regression test verifies selection after feature generation. The final campaign is rerun after the correction.

`research/benchmark_change_review.json` records the earlier mode-boundary change's impact assessment against the preserved preliminary campaign. Final software tests and the final benchmark retain their respective source fingerprints. An affected model or dataset recipe change requires a fresh experiment rather than rewriting an earlier result's source identity.

## Interpreting model comparisons

Different configured detectors may use different representations: matrix models can use completed-window summary features; temporal models use raw ordered sequences. The effective representation is part of the configuration. Do not attribute an improvement solely to architecture when representation, context duration, calibration size or data availability differs.

The default Autoencoder benchmark uses a short, bounded CPU training budget. It is an execution and exploratory comparison, not a fully optimized neural study. Standard preprocessing and empirical thresholds can be overwhelmed by unrepresented operating modes. An anomaly score can also reflect property-model error, sensor dynamics, a changed boundary condition or an unresolved unit.

## External integrations

`research/integration_contracts.json` records validation with real PRISM and lh2dt objects and pinned SAGA schema classes. These checks do not execute a physical station, validate a PSA process, call an LLM, or establish correctness of a consequence model. Live end-to-end integration must record solver/source versions, request/response hashes, clocks, failures and the applicable physical validation scope.

## Remaining qualification work

- Add independent assets/sites and predeclared challenge conditions.
- Obtain more fully nominal hydraulic experiments before estimating small tail probabilities.
- Establish finer fault-onset evidence and assess native-resolution compressor data.
- Run controlled hyperparameter searches on development data and confirm selected models on untouched data.
- Assess sensor noise, delay, range, dropout and unknown-mode stress conditions at the intended deployment rate.
- Validate graph topology, spatial layout and physical residual assumptions for the actual installation.
- Evaluate actual latency/memory with the chosen libraries and hardware; reference-query library adapters can be expensive.

These are scientific/deployment qualification tasks. They do not change the executable method and contract coverage recorded for this research release.
