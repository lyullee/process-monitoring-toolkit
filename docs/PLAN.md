# Execution plan

Date: 2026-10-25 (Asia/Seoul).

The deliverable is an independently documented Python toolkit for process signal monitoring. Data access and reproducibility precede model comparisons. The initial public release is a research implementation; measured detection performance is always tied to a named dataset, split, preprocessing recipe and model configuration.

## Milestones and completion evidence

1. Survey process datasets, document access and reuse conditions, download eligible originals into an ignored local cache, and record hashes, archive inventories and metadata. Deliver a tracked catalog and an acquisition manifest. Do not infer permission from public visibility.
2. Establish immutable signal, quality, time, episode and provenance contracts. Implement dataset loaders, causal feature windows, explicit unit transformations, and separated training/calibration/test partitions. Labels and simulation fault metadata must not become features.
3. Implement configurable rules and statistical detectors, established machine-learning adapters, modern optional library adapters, and trainable temporal/reconstruction/graph/generative families. Each exposed implementation must run; incomplete ideas remain explicitly outside the executable registry.
4. Add CoolProp thermodynamic features, residual contracts and explicit adapters for h2station, lh2dt, PRISM, SAGA and PSA traces. Preserve source timestamps, measured/predicted origin and units. Integration payload tests are distinct from live service verification.
5. Execute deterministic tests and real-data baseline benchmarks. Keep normal-only fitting separate from threshold calibration and untouched test evaluation. Report missing labels, abstention, event detection delay and false alarms where those quantities are identifiable. No synthetic-data result is presented as experimental validation.
6. Write installation, user, API, scientific method, data, verification, development, limitations, and research-handoff documentation. Export a source-only release, audit its file inventory, preserve third-party notices, and verify an isolated wheel installation.

## Implementation decisions

- Original code and documentation use MIT terms. Data retains its original terms and remains outside source distributions.
- Use maintained NumPy/SciPy/scikit-learn/PyTorch APIs rather than copying third-party implementations. Optional PyOD and STUMPY adapters expand coverage. Pin the environment used for measured results.
- A recently published method is a candidate until a frozen comparison establishes an improvement; retain strong classical baselines.
- Classifiers require labels. Novelty detectors can fit on normal data. Fixed rules need engineering settings, not model fitting. Distinguish all three in the public registry.
- Large training campaigns and full deployment qualification are recorded independently from implementation tests.
- Preserve every negative result, data-access failure, and unresolved source ambiguity in tracked research records.

## Initial release completion

The 0.1.0 research release completed acquisition of six official archives (298,600,537 compressed bytes), exposes 72 named detector configurations, passed 117 local tests without skips, completed all 31 final exploratory cases and passed the real-object/schema checks for three external integrations. Five external projects have explicit adapter boundaries. Source, sdist and wheel inventories and an isolated wheel fit/calibrate/score check passed; exact files and hashes are recorded in the separate release-audit sidecar.

The nine delivery requirements are mapped to evidence and limitations in `research/acceptance_matrix.json`. Research implementation and source-release preparation are complete. Remote publication, remote CI, cross-platform qualification and plant-level efficacy remain distinct future actions.

## Research continuation

The machine-readable state is `research/state.json`. Resume from its next actions and validate all file hashes before reusing cached inputs. Run `python -m pytest` after changing an executable contract. Update the state, validation report and development log whenever a milestone changes.
