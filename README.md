<div align="center">

# Process Monitoring Toolkit

**Turn process signals into traceable anomaly scores, fault evidence, and monitoring events.**

![Process Monitoring Toolkit architecture](docs/assets/overview.svg)

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-166534)](LICENSE)
[![Research release](https://img.shields.io/badge/Release-0.1.0-0F766E)](docs/RELEASE.md)
[![GitHub Actions](https://github.com/lyullee/process-monitoring-toolkit/actions/workflows/verify.yml/badge.svg)](https://github.com/lyullee/process-monitoring-toolkit/actions/workflows/verify.yml)
[![Local verification](https://img.shields.io/badge/Local_tests-117_passed-166534)](research/verification_summary.json)
[![Exploratory runs](https://img.shields.io/badge/Recorded_experiments-31-6D28D9)](docs/BENCHMARK_RESULTS.md)

[Quick start](#quick-start) · [User guide](docs/USER_GUIDE.md) · [Method catalog](docs/MODULE_CATALOG.md) · [Architecture](docs/ARCHITECTURE.md) · [Results](docs/BENCHMARK_RESULTS.md) · [Developer handbook](docs/DEVELOPER_HANDBOOK.md)

</div>

<!-- readme-navigation:start -->
**On this page**

- **Scope** · [What this project does](#what-this-project-does) · [How the components fit together](#how-the-components-fit-together)
- **Getting started** · [Choose a starting point](#choose-a-starting-point) · [Quick start](#quick-start)
- **Evidence and limitations** · [Data and measured results](#data-and-measured-results) · [Reproduce the evidence](#reproduce-the-evidence) · [Scope, contribution and reuse](#scope-contribution-and-reuse)
<!-- readme-navigation:end -->

## What this project does

Process Monitoring Toolkit is a modular Python research framework for monitoring pressure, temperature, flow, vibration, electrical and other process signals. It brings engineering rules, statistical references, classical machine learning, temporal neural models and thermodynamic residuals behind a common signal contract.

The workflow is explicit: **prepare trustworthy signals → fit a reference → calibrate independently → score operation → apply an alarm policy → preserve the evidence**. Replace one component without rebuilding the surrounding application. A simulator can supply predictions, a historian can supply observations, and a downstream service can consume the same structured result.

It is intended for researchers and engineering developers who need to inspect score meaning, reproduce experiments and integrate monitoring into existing Python projects. An alarm indicates deviation from a configured reference; identifying a physical cause requires additional evidence.

## At a glance

| Capability | Included in the research release |
|---|---|
| Detection | **72 named configurations** across rules, statistics, subspaces, clustering, novelty detection, classification, reconstruction, forecasting, graphs and generative models |
| Data | **6 official UCI archives**, approximately **299 MB compressed**, with verified hashes, explicit loaders and aggregate audits |
| Verification | **117 local tests passed**, without skips in the recorded full environment; **31 final exploratory benchmark runs** completed |
| Physics | CoolProp state evaluation, independent state pairs, and mass, energy and model/measurement residuals |
| Integration | Adapters for hydrogen-station-sim, lh2dt_models, PRISM, SAGA-PY and PSA-Dyna; actual object/schema checks for three projects |
| Operation | Causal windows, observed modes, bounded streaming histories, quality abstention and elapsed-time alarm persistence |
| Reproducibility | Versioned configuration, source/environment/split hashes, model recipes, retained failures and source-only packages |

The detector count includes architecture variants and configurations, not 72 independently invented algorithms. The local-test badge reports saved local evidence, not a hosted-CI result or field qualification.

## Choose a starting point

| Available knowledge or data | Start with | Required preparation |
|---|---|---|
| Approved engineering limits | `bounds`, `fuzzy_rules`, physical residuals | Units, limits, uncertainty, rule meaning and alarm policy |
| Representative normal operation | `robust_z`, `pca`, `isolation_forest`, `hbos` | Normal training reference and separate normal threshold-calibration data |
| Normal and known-fault labels | `random_forest`, `extra_trees`, `hist_gradient_boosting`, `xgboost` | Labeled model fitting and an independently selected operating threshold |
| Temporal relationships matter | `dynamic_pca`, `lag_ridge`, `arima`, `lstm`, `tcn`, `transformer` | Causal histories, sampling/gap policy and training budget |
| A meaningful sensor graph exists | `graph_conv`, `graph_attention`, `graphsage`, `deep_graph_infomax` | Explicit adjacency matching channel order and representative sequences |
| A trustworthy process model exists | CoolProp and prediction residuals | State assumptions, measurement locations, boundaries and model uncertainty |

The registry contains **2 untrained rule configurations, 62 normal-reference configurations and 8 labeled configurations**. Statistical parameter estimation counts as learning. Feature extraction and physics utilities are additional components outside that count. See the [full catalog](docs/MODULE_CATALOG.md).

## Quick start

### Install

Python **3.12** is recommended for reproducing the recorded environment. The core package targets **3.11+**. Run from the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[thermo,statistics,pyod,dev]"
python examples/python_api.py
process-monitor list
```

Activate the environment or use its Python executable explicitly. For all optional families, first install an appropriate official CPU Torch wheel:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[deep,matrix-profile,image,boosting]"
```

| Extra | Adds |
|---|---|
| `thermo` | CoolProp thermodynamic properties |
| `statistics` | statsmodels ARIMA and exploratory STL |
| `pyod` | PyOD detectors and `combo` for FeatureBagging |
| `deep` | PyTorch reconstruction, generative, temporal and graph models |
| `matrix-profile` | STUMPY subsequence comparison |
| `image` | scikit-image numerical image descriptors |
| `boosting` | XGBoost classification |
| `dev` | Tests, formatting, builds and dependency inventories |

`requirements-validated.txt` is the exact Windows CPU verification snapshot. It is not a universal platform lock or an assertion that every external simulator can share one environment.

### Fit, calibrate and score

This self-contained example uses project-authored synthetic signals to demonstrate the API. It does not establish real-plant accuracy.

```python
import numpy as np
from process_monitoring import Monitor, SignalBatch, WindowFeatures, create_detector

rng = np.random.default_rng(7)

def signals(rows, shift=0.0):
    return SignalBatch(
        time_s=np.arange(rows, dtype=float),
        values=rng.normal(size=(rows, 3)) + shift,
        channels=("pressure_residual", "temperature_residual", "flow_residual"),
        units=("1", "1", "1"),
        origin="synthetic",
    )

training = signals(500)
calibration = signals(200)
operation = signals(100, shift=2.0)

monitor = Monitor(
    create_detector("isolation_forest", n_estimators=200, random_state=7),
    WindowFeatures(window=12, statistics=("mean", "std"), max_gap_s=2.0),
)
monitor.fit(training)
monitor.calibrate(calibration, false_alarm_fraction=0.01)
result = monitor.score(operation)

usable_scores = result.scores[result.valid]
alarm_times = result.time_s[result.valid & result.alarms]
```

`valid=False` means **no usable decision**, for example during warmup or across a gap. Do not count it as healthy operation. Calibration estimates an empirical quantile; `0.01` does not guarantee a future 1% false-alarm rate under changing conditions.

### Attach real signals

```python
from process_monitoring.datasets import load_csv

dataset = load_csv(
    "signals.csv",
    channels=["PT", "TT", "FT"],
    time_column="time_s",
    units=["Pa", "K", "kg/s"],
    episode_column="run_id",
    mode_column="operating_mode",
    label_column="fault_label",
    origin="historian_measured",
)
```

Select channels explicitly. Labels, experiment identifiers and modes remain outside the numerical measurement matrix. Split data before constructing overlapping windows. The [user guide](docs/USER_GUIDE.md) covers reference selection, supervised training, mode-specific monitoring, streaming, alarms and saved models.

## How the components fit together

```mermaid
flowchart LR
    A[Historian / CSV / simulator] --> B[Adapter and explicit units]
    B --> C[SignalBatch: clock, quality, episodes, modes]
    C --> D[Causal features or raw sequences]
    D --> E[Configured detector]
    P[CoolProp / process predictions] --> R[Physical residual features]
    R --> C
    E --> F[Independent threshold calibration]
    F --> G[Scores + validity + alarms]
    G --> H[Persistence / recovery / latching]
    G --> I[PRISM / SAGA / application]
    G --> J[Evaluation and provenance]
```

Four meanings remain separate: **measurement quality**, **statistical novelty**, **known-fault classification** and **physical explanation**. An invalid signal does not become a healthy observation. An outlier does not automatically become a release scenario or a proven root cause. See [architecture and execution semantics](docs/ARCHITECTURE.md).

## Thermodynamic and project integration

```python
from process_monitoring.thermo import CoolPropFeatures

hydrogen = CoolPropFeatures(fluid="Hydrogen", backend="HEOS")
state = hydrogen.state(pressure_pa=2.0e6, temperature_k=293.15)
rho = state.density_kg_m3
enthalpy = state.enthalpy_j_kg
```

Use absolute pressure and SI quantities. For saturation, choose an independent pair such as `state_from("P", pressure_pa, "Q", 0.0)`. Inventory residuals require a declared control volume and complete boundary terms; property evaluation alone does not validate a process model.

| Existing project | Connection | Verified boundary |
|---|---|---|
| [hydrogen-station-sim](https://github.com/lyullee/hydrogen-station-sim) | Selected sensor frames → SI signals; injected truth excluded | Local adapter cases and reviewed source contract |
| [lh2dt_models](https://github.com/lyullee/lh2dt_models) | `ObservationTable` → measurements and validity | Actual public Python object |
| [PRISM](https://github.com/lyullee/prism) | SI frames and explicit tag mappings | Actual frame, mapping and normalizer objects |
| [SAGA-PY](https://github.com/lyullee/saga-py) | Structured HAZOP and sensor-explanation requests | Pinned schemas; no live LLM call |
| [PSA-Dyna](https://github.com/lyullee/psa-dyna) | Cycle/slot traces → signals and operating context | Explicit CSV adapter contract |

The [integration guide](docs/INTEGRATION.md) records revisions, unit/clock rules, dependency conflicts and a station/SAGA route mismatch. Typed-object and JSON boundaries let external solvers retain separate compatible environments.

## Data and measured results

Acquisition uses official archives, verifies ZIP integrity and hashes, and records attribution and licensing evidence. Original data is excluded from source releases.

| Dataset | Acquired observations | Important interpretation |
|---|---:|---|
| Hydraulic condition monitoring | 2,205 independent cycles | Only 21 fully nominal four-component cycles; weak support for low false-alarm tails |
| MetroPT-3 compressor | 1,516,948 records | Maintenance-report intervals; median observed spacing 10 seconds |
| Gas turbine emissions | 36,733 records | No distributed fault labels |
| Water treatment plant | 527 records | Missing measurements; no numeric-row class labels |
| AI4I predictive maintenance | 10,000 records | Synthetic; identifiers and failure flags excluded from features |
| SECOM manufacturing | 1,567 items | High-dimensional missing values; item pass/fail labels |

An illustrative MetroPT-3 comparison uses February for fitting, March for calibration and April onward for testing, with deterministic stride 60 and a recorded representation per method:

| Configuration | ROC-AUC | Point F1 |
|---|---:|---:|
| PCA | 0.9901 | 0.7351 |
| Lag ridge | 0.9821 | 0.6891 |
| Autoencoder, 5 epochs | 0.9883 | 0.6818 |
| COPOD, budgeted reference | 0.9864 | 0.6616 |
| Isolation Forest | 0.9862 | 0.5792 |

These are exploratory, dataset-specific results. Representations, context windows, learning regimes and reference sizes differ. Recency or complexity is not evidence of superiority. The initial SECOM recipe performs poorly, and its results remain visible. Read [all 31 results](docs/BENCHMARK_RESULTS.md), [data findings](docs/DATA.md) and [evaluation definitions](docs/VALIDATION.md) before reusing a number.

## Reproduce the evidence

```bash
python scripts/acquire_initial_data.py
python scripts/audit_datasets.py
python scripts/run_verification.py
python scripts/benchmark.py
python scripts/summarize_research.py
python scripts/inventory_environment.py
python scripts/build_release.py
```

External object/schema checks have a separate setup in [INTEGRATION.md](docs/INTEGRATION.md). Benchmarks require the relevant extras and reacquired data; package builds require `dev`. Environment versions, source hashes, split identities, failed attempts and distribution inventories are retained in `research/`.

## Documentation map

| Document | Contents |
|---|---|
| [User guide](docs/USER_GUIDE.md) | Complete application workflow, configuration, training, streaming and troubleshooting |
| [Module catalog](docs/MODULE_CATALOG.md) | Every detector name, learning regime and optional dependency |
| [Architecture](docs/ARCHITECTURE.md) | Data movement, time/state semantics, quality, units and module responsibilities |
| [Python API](docs/API.md) | Public objects, methods, extension contracts and important parameters |
| [Methods](docs/METHODS.md) | Score definitions, assumptions and implementation boundaries |
| [Data](docs/DATA.md) | Source attribution, actual file findings, labels, missingness and access decisions |
| [Benchmark results](docs/BENCHMARK_RESULTS.md) | Experiment tables, reference budgets and interpretation |
| [Verification](docs/VALIDATION.md) | Tested invariants, metrics, partitions and remaining qualification |
| [Integration](docs/INTEGRATION.md) | Project protocols, exact revisions and physical/service boundaries |
| [Developer handbook](docs/DEVELOPER_HANDBOOK.md) | Code navigation, design rationale, extending methods and maintenance |
| [Development log](docs/DEVELOPMENT_LOG.md) | Decisions, defects, corrected assumptions and negative results |
| [Research handoff](docs/RESEARCH_HANDOFF.md) | Recreate the environment, resume studies and retain evidence |
| [Release guide](docs/RELEASE.md) | Inventories, excluded assets, notices and publication scope |
| [Plan and acceptance](docs/PLAN.md) | Milestones and delivery evidence |

## Scope, contribution and reuse

This is a **research implementation**. Software verification, a dataset result, a live-service exchange and useful plant performance are distinct evidence levels. Protection-system certification, automatic root-cause identification, calibrated accident frequencies and cross-plant effectiveness are outside the release claims.

Follow the [developer handbook](docs/DEVELOPER_HANDBOOK.md) when contributing: define the signal and score contract, test the claimed behavior, preserve causal boundaries, compare against frozen baselines and retain failed runs. Configuration and data selection are part of the method being evaluated.

Project-written code and documentation use [MIT](LICENSE). External libraries and datasets retain their conditions; see [third-party notices](THIRD_PARTY_NOTICES.md) and [dataset attribution](research/datasets.json). Raw signals, weights, source-page caches and credentials are excluded from public source packages. The recorded review does not guarantee legal freedom for every future combination or application.
