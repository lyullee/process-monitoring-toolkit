# Developer handbook

## 1. Start from the implementation and evidence

Read [ARCHITECTURE.md](ARCHITECTURE.md), [API.md](API.md), [VALIDATION.md](VALIDATION.md) and `research/state.json` before changing behavior. Read [DEVELOPMENT_LOG.md](DEVELOPMENT_LOG.md) to understand why apparently convenient shortcuts were rejected. The public source tree and recorded experiment protocol are the handoff boundary; no prior conversation is needed to understand the intended contracts.

The first release is an independently written research implementation using maintained libraries through declared Python interfaces. Method-family names describe the construction implemented here. They do not claim exact reproduction of every result associated with that family in the literature.

## 2. Navigate the repository

```text
src/process_monitoring/
  contracts.py         # immutable signal arrays and aligned result export
  features.py          # causal completed-window features and sequences
  preprocessing.py     # explicit imputation, selection and spectral analysis
  registry.py          # discoverable factories and optional extras
  pipeline.py          # fit / calibrate / score and observed-mode wrapper
  streaming.py         # bounded context and source-local state
  detectors/           # rules, classical, temporal, neural and optional adapters
  thermo.py            # CoolProp states and physical residual arithmetic
  adapters.py          # project-specific input/output boundaries
  quality.py           # quality candidates without automatic cause assignment
  events.py            # elapsed-time alarm state machine
  evaluation.py        # point/event metrics and valid exposure
  provenance.py        # source, environment and model recipes
  config.py / cli.py   # versioned declarative workflows
scripts/               # acquire, inspect, compare, verify and package
tests/                 # analytic, lifecycle, causality and integration cases
examples/              # project-authored example signals and configuration
docs/                  # user, scientific, developer and handoff documentation
research/              # aggregate execution evidence and decisions
third_party_licenses/  # retained dependency notices
```

`data/raw/`, `data/evidence/`, `data/processed/`, `artifacts/`, `.venv/`, `build/` and `dist/` are local working products excluded from the source tree. Do not relocate raw signals into `research/` to bypass that separation. Track attribution, recipes, split identities and aggregate metrics instead.

## 3. Establish a development environment

Use a fresh Python 3.12 environment for the recorded full configuration. Install an appropriate official CPU Torch wheel and then this project's extras. The exact dependency snapshot is `requirements-validated.txt`; it contains development tools as well as runtime dependencies.

```bash
python -m venv .venv
# Activate the environment using your shell's normal activation command.
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[thermo,statistics,pyod,deep,matrix-profile,image,boosting,dev]"
python -m pip check
python scripts/run_verification.py
```

For core-only development, omit unrelated extras and report the actual optional-test skips. A skipped optional model is not verified coverage. Resolve external solvers separately when their version constraints conflict. Do not change this environment's SciPy/Torch pins merely to make an unrelated integration import without recording and retesting the full dependency change.

## 4. Add a matrix detector

A matrix detector receives a finite two-dimensional feature matrix. It learns a fixed reference and returns one aligned score per query row, with larger values indicating stronger deviation. The following independently written example computes a normal-reference absolute-distance score:

```python
import numpy as np
from process_monitoring.detectors.base import Detector, matrix
from process_monitoring.registry import DetectorSpec, register_detector

class MedianDistance(Detector):
    def __init__(self, scale_floor=1e-6):
        if scale_floor <= 0:
            raise ValueError("positive scale_floor required")
        self.scale_floor = scale_floor

    def fit(self, x, y=None):
        a = matrix(x, minimum_rows=3)
        self.center = np.median(a, axis=0)
        self.scale = np.maximum(
            np.median(np.abs(a - self.center), axis=0), self.scale_floor
        )
        return self

    def score_samples(self, x):
        a = matrix(x)
        return np.max(np.abs(a - self.center) / self.scale, axis=1)

register_detector(
    DetectorSpec(name="median_distance_example", family="custom", training="normal"),
    MedianDistance,
)
```

After registration, use `create_detector` and `Monitor` normally. The scale in this example is an uncorrected median absolute deviation; do not describe it as a Gaussian standard deviation without the relevant normalization. This example demonstrates a contract, not a claim of a superior method.

Keep optional imports inside the relevant factory or constructor so installing the core package does not require every neural or scientific extension. Declare the optional extra in `pyproject.toml`, inventory its actual license and include the retained notice. An upstream public API is preferable to copying its source into this repository.

## 5. Declare temporal and state requirements

The base `Detector` declares `training`, `sequence`, `reset_per_segment` and `requires_contiguous_fit`. These flags express different concerns:

| Flag | Meaning | Consequence |
|---|---|---|
| `training="none"` | Caller-supplied engineering settings | No learned statistical reference; threshold meaning remains explicit |
| `training="normal"` | Normal/reference population required | Caller must establish reference suitability |
| `training="labeled"` | Labeled fitting required | Aligned labels and normal-class definition must be checked |
| `sequence=True` | Consume raw batches through batch-specific temporal methods | Complete sequence windows and aligned output required |
| `reset_per_segment=True` | Row scoring has sequential query state | The pipeline must reset state between valid segments |
| `requires_contiguous_fit=True` | Training rows cannot represent independent segments | Reject discontinuous/changed-mode fitting histories |

For a raw-sequence implementation, implement `fit_batch` and `score_batch` in addition to the abstract matrix methods, rejecting inappropriate direct matrix use clearly. Use the existing `sequence_windows` boundary rules rather than a sliding-array shortcut that ignores quality or run identity. Preserve endpoint alignment and warmup NaNs.

A custom sequential matrix detector also needs an explicit streaming-state adapter if it is not one of the supported built-in state machines. Merely setting `reset_per_segment=True` does not teach `StreamingMonitor` how to maintain arbitrary estimator state efficiently. Document unsupported streaming behavior instead of recomputing an unbounded history silently.

## 6. Test scientific behavior rather than method names

Useful tests establish a reason to trust a claimed behavior:

- An analytic limit crossing has the expected sign and alarm comparison.
- A closed synthetic mass/energy ledger has the expected residual; an unaccounted term changes it correctly.
- Adding future query rows leaves an earlier score unchanged.
- No window spans an invalid measurement, gap, episode or observed-mode change.
- Batch and streaming decisions agree for the supported configuration.
- A refit or reference update invalidates calibration.
- A saved, trusted artifact preserves scores and rejects a hash mismatch.
- Explicit unit and pressure-basis conversion agrees with the receiving contract.

Short fit/score tests demonstrate implementation execution; they do not establish useful fault discrimination or neural convergence. Do not write a test that merely copies the implementation's equation into another function with the same assumptions. Prefer a known case, invariant or independent reference call.

Run affected tests during development, then the complete required verification when the change alters an executable contract or exposed family. Avoid repeatedly running unrelated checks after a purely editorial change; validate links, examples, packaging and generated-document consistency instead.

## 7. Maintain a causal library adapter

Inspect the upstream implementation's scoring semantics. A function called `decision_function` may still depend on the entire query population. The toolkit discovered that behavior through prefix tests and uses one-query or frozen-reference-plus-query paths where necessary.

When updating such an adapter, evaluate three properties separately: score orientation, independence from future queries and live computation cost. A fast transductive batch call cannot replace the causal path without changing the monitoring question. Any approximate reference budget belongs in the recorded configuration and experiment recipe.

Feature/reference selection must happen at the right stage. The first reference-budget implementation selected sparse raw rows and destroyed compressor feature histories. The correction selects completed feature rows after normal-training scaling; a regression verifies both reference shape and full-training scaler statistics. Keep that distinction when adding nearest-neighbor or density reference compression.

## 8. Add or change a dataset

Use an official source and verify actual access and stated reuse conditions. Record title, creators where supplied, DOI, source/download URLs, license, byte count, retrieval time and original SHA-256. Public visibility is not sufficient evidence of redistribution rights. Access failures and conflicting license statements belong in the research record.

Parse the actual archive before deciding what can be evaluated. Count rows/features, missingness, constant columns, unique timestamps, sampling differences and label values. Determine whether a label denotes a point fault, a broad report interval, an experiment condition or an item outcome. Do not manufacture onset times from whole-cycle labels.

Update acquisition, loader, audit, attribution and data documentation together. The archive loader requires the verified manifest and checks the hash before reuse. If an official archive changes, investigate the new version instead of silently rewriting the pinned hash. A custom local CSV is supported through its own explicit schema and provenance.

## 9. Design an experiment before reading its result

Record the task, source hashes, labels, partition unit, actual indices, representation, missingness policy, normal-reference selection, model parameters, threshold rule, training budget and intended metrics. Freeze the development/calibration/test roles. Fit feature selection, imputation and scaling on training data only.

For a labeled learner, preserve the fault examples legitimately available for training; for a novelty learner, use the declared normal population. Those models consume different information, which is part of the comparison. Similarly, a raw temporal model and a matrix model with completed-window summaries do not differ only in architecture.

`scripts/benchmark.py` records the six initial recipes and writes results after every run. It catches and retains individual failures so a partial campaign is inspectable. `campaign_complete` becomes true only after all declared cases are attempted. The release audit expects the initial campaign's 31 cases; change that expectation deliberately when creating a new release protocol.

Preserve negative results. Unlabeled data supports execution or drift descriptions, not invented classification accuracy. If a metric is undefined, retain null. Never inflate event performance by expanding one alarm retrospectively across every row of a labeled interval.

## 10. Extend an external integration

Use exact reviewed source revisions or published versions. Write a minimal contract check against actual public objects/schemas where possible, while retaining local tests that do not need the external runtime. Keep downloaded source snapshots and integration targets ignored.

Explicitly map source tags to quantities, canonical channels, units, pressure basis, component identity and sensor location. Preserve invalid quality and source/arrival-clock meaning. Keep injected truth outside features. If an external model changes its numerical physics or release gates, a schema passing is not evidence that the new trace is a trustworthy training population.

A live exchange requires a separate authorized test with recorded request/response schemas, clocks, failures and service versions. The existing schema checks do not call an LLM or validate operator decisions. Do not add an automatic HTTP post to a transformation helper that callers reasonably expect to be local and reversible.

## 11. Preserve reproducibility without bundling private signals

The source fingerprint identifies executable package files. Experiment records add script and split hashes. A trusted model recipe adds the configured representation, channels, units, environment, calibration information and artifact hash. These records serve different purposes; none substitutes for the others.

If executable code changes after a measurement, rerun affected cases. If a change cannot affect an old recipe, retain the original result identity and write a hash-bound impact decision rather than changing its fingerprint. Documentation-only changes normally require document/package verification, not a new model-training campaign.

Use clear versioned JSON schemas. Reject unknown fields to catch misspelled settings. Avoid adding absolute private filesystem paths, credentials, raw rows or private service responses to tracked records. Aggregate test output must be reviewed before publication.

## 12. Prepare a release

```bash
python scripts/run_verification.py
python scripts/summarize_research.py
python scripts/inventory_environment.py
python scripts/build_release.py
```

The build script checks required documents and evidence, audits relative Markdown links and prohibited archive members, builds a wheel/sdist/source ZIP, installs the wheel into an ignored target and verifies that imports resolve to that wheel copy. It executes a rule and a learned fit/calibrate/score path, then records package hashes and inventories in a separate sidecar.

Review actual Git candidates independently of the ZIP. Ensure caches, raw archives, source-page snapshots, model artifacts and credentials remain ignored. Include the external attribution and notices. Do not publish another project's code or data merely because an integration test imported it locally.

After publication, inspect the actual hosted CI run and record its result. The workflow file itself is not proof that remote CI ran. Check README rendering, diagrams, links and source file placement in the actual repository. See [RELEASE.md](RELEASE.md) for the complete distribution boundary and [RESEARCH_HANDOFF.md](RESEARCH_HANDOFF.md) for subsequent scientific work.
