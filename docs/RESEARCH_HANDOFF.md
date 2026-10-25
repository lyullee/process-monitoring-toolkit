# Research handoff

## Resume from evidence

Read `research/state.json`, `docs/VALIDATION.md`, `research/verification_summary.json` and `research/benchmarks/results.json` first. These files distinguish implemented behavior, executed experiments and unresolved qualification. `research/source_fingerprint.json` identifies the source used for the recorded environment. Compare the source hash before reusing a result.

## Recreate the research environment

Use Python 3.12 and a fresh virtual environment. Install the CPU Torch wheel from the official PyTorch index, then install this project with all requested extras:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[thermo,statistics,pyod,deep,matrix-profile,image,boosting,dev]"
.venv\Scripts\python -m pip install -r requirements-validated.txt
.venv\Scripts\python scripts/acquire_initial_data.py
.venv\Scripts\python scripts/audit_datasets.py
.venv\Scripts\python scripts/run_verification.py
.venv\Scripts\python scripts/benchmark.py
```

The requirements file records one Windows CPU environment, including development tools; it is not a universal cross-platform lock. If the recorded Torch wheel is unavailable for a target platform, resolve an appropriate official wheel, record the change and rerun checks. Network services and upstream packages can change. The source-hash checks intentionally reject silently changed datasets.

The six raw archives are not committed. Their official download URLs, DOI, attribution, retrieval records and SHA-256 values are in `research/datasets.json` and `research/acquisition_manifest.json`. Original archives must be acquired again. Their creators retain their original rights and CC BY attribution requirements. Original source pages are evidence caches, not redistribution inputs.

## Extend a method

1. Implement `Detector` with higher-is-more-anomalous scores; declare whether it needs labels, sequences or uninterrupted histories.
2. Register a factory and metadata through `register_detector`. Keep third-party imports optional and declare the extra.
3. Add analytic tests for the behavior actually claimed. Include future-prefix invariance, quality/gap/episode boundaries and saved-model behavior where applicable.
4. Use training data to estimate references and preprocessing. Use separate normal calibration data for thresholds. Preserve test labels exclusively for evaluation.
5. Record source/environment/configuration/split hashes and all failed runs. Regenerate environment and detector inventories after changing dependencies or exposed methods.

For an external simulator, convert its output through explicit channel mappings first. Preserve measurement versus prediction origin. Align physical predictions using the residual API and verify units, absolute/gauge pressure, clocks, species and state assumptions. An injected scenario flag is a label, never a measured input feature.

## Priority scientific work

- Start with MetroPT-3 at native resolution, adding finer fault-onset annotations and distinguishing operating mode changes from faults. Keep a future confirmation period unavailable to model selection.
- For hydraulic experiments, obtain more fully nominal cycles before estimating small false-alarm tails. Existing stratified cycle results are exploratory discrimination results.
- Compare robust statistics, PCA, Isolation Forest, HBOS, ECOD/COPOD and supervised trees where valid labels exist. Use a declared development budget before comparing neural models.
- Evaluate thermodynamic residuals against known instrumentation uncertainty and independent process measurements. CoolProp calculations do not validate sensor locations, phase assumptions or a dynamic process model.
- Validate end-to-end h2station/lh2dt/PRISM/SAGA/PSA exchanges in separate compatible environments. Current evidence includes schema/object checks and local adapter tests; no live-service or physical qualification is implied.
- Review TEP/HAI/SWaT/WADI/SKAB access and terms before adding them. Do not bypass access restrictions or treat source-code licensing as automatic permission for separate data.

## Preserve the audit trail

Append design changes and negative findings to `docs/DEVELOPMENT_LOG.md`. Update `research/state.json` after each milestone. Recreate `research/verification_summary.json`, benchmarks and the distribution audit after an affected implementation changes. Keep raw signals, trained weights, credentials and private service responses out of source releases. Save experiment configurations and aggregate metrics instead.

The repository is sufficient to continue implementation and reproduce the recorded protocol after reacquiring dependencies/data. Reaching useful plant-specific performance requires new experiments; the release does not claim that all exposed configurations are already scientifically optimized.
