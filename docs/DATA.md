# Data sources, acquisition and interpretation

## Reproducible acquisition

Run `scripts/acquire_initial_data.py` from an installed development environment. It downloads declared official UCI archives into `data/raw/<id>/source.zip`, verifies ZIP integrity, records SHA-256 and byte counts, and saves official landing-page/license and metadata evidence under the ignored `data/evidence/` directory. It never executes downloaded content.

The tracked catalog is `research/datasets.json`; the full archive inventory is `research/acquisition_manifest.json`. Dataset titles, creators, DOI and terms are kept with every source record. Raw data is not included in the wheel, source distribution or repository release ZIP. This separation does not remove attribution obligations for derived outputs.

## Acquired sources

| ID | Official source | Observations and labels | Intended evaluation |
|---|---|---|---|
| hydraulic | [UCI 447](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems), DOI 10.24432/C5CW21 | 2,205 completed 60 s experiments; cooler/valve/pump/accumulator condition values | Experiment-level condition discrimination |
| metropt3 | [UCI 791](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset), DOI 10.24432/C5VW3R | 1,516,948 compressor records, 15 signals; four maintenance-report fault intervals | Chronological compressor monitoring against reported intervals |
| gas_turbine | [UCI 551](https://archive.ics.uci.edu/dataset/551/gas+turbine+co+and+nox+emission+data+set), DOI 10.24432/C5WC95 | 36,733 hourly aggregate records, 11 measurements; no fault labels | Execution, operating-shift and residual studies; no fault-accuracy claim |
| water_treatment | [UCI 106](https://archive.ics.uci.edu/dataset/106/water+treatment+plant), DOI 10.24432/C5FS4C | 527 daily observations, 38 numeric variables; no labels in the distributed numeric rows | Missing-data and process-state studies |
| ai4i | [UCI 601](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), DOI 10.24432/C5HS5C | 10,000 synthetic records; overall failure and component failure flags | Synthetic classification and leakage checks |
| secom | [UCI 179](https://archive.ics.uci.edu/dataset/179/secom), DOI 10.24432/C54305 | 1,567 manufacturing items, 590 numerical measurements; pass/fail | High-dimensional manufacturing classification |

At acquisition, these six official landing pages declared CC BY 4.0. The license requires appropriate attribution, a license link and identification of modifications. Original data ownership and licenses are not replaced by the project's MIT license. Use the current official source and retained evidence to review terms again for a new publication or redistribution.

Creator names are preserved as supplied by UCI, including source spelling. The current AI4I and gas-turbine API records leave the creator array empty; their official title/DOI/repository citations remain the attribution basis. AI4I additionally identifies S. Matzka's introductory publication on its official landing page. An empty metadata field is not a claim that the data has no author.

## Findings that affect experiments

### Hydraulic system

Measurements have multiple rates within each cycle. The cycle loader calculates summaries from 14 physical sensor channels and excludes virtual cooling/efficiency channels by default. Targets never enter the feature matrix. The trace loader aggregates within a cycle to 1 Hz means and preserves cycle boundaries.

Only 21 cycles meet the fully nominal four-component condition definition; ten also meet the supplied stable flag. This is insufficient for a precise empirical tail probability when divided among training, calibration and test. The exploratory benchmark reports that limitation. Independent-cycle stratification is an experiment-level comparison and must not be called future-time generalization. A cycle label does not establish a fault's onset inside that cycle.

### MetroPT-3

Actual timestamp differences have a median of 10 seconds in the acquired file, despite differing sampling-rate descriptions in source text. The loader uses actual timestamps. The source timezone is unspecified and is not replaced with the development machine's timezone.

Maintenance reports identify four broad air-leak intervals. They are proxy event labels. Absence of a report is not independent proof that every other sample is healthy. The benchmark uses February for reference fitting, March for threshold calibration, and April onward for testing. Stride=60 is a deterministic reduction of recorded rows; it is not a new claim about the instrument's native sampling frequency.

### Gas turbine

Dates are omitted, with rows ordered within annual files. Missing calendar gaps cannot be reconstructed from a row index. The benchmark uses declared ordered-record partitions and excludes event timing claims. The reported CDP unit/value scale is unresolved for physical state calculations, so those measurements are not blindly passed into thermodynamic equations.

### Water treatment

The acquired rows contain 591 missing numeric entries; 380 rows are complete. This differs from a missing-value flag on the current landing page. Missing values are preserved by the loader. A task description about plant classes does not create labels that are absent from the distributed rows.

### AI4I

This is synthetic data. Product identifiers and target/failure flags are excluded from features. Ordered records do not provide physical elapsed time. Numerical classification checks on this source are not experimental validation on a plant.

### SECOM

All acquired rows contain at least one missing measurement. The audit finds 41,951 missing entries and 116 observed constant columns. The tabular benchmark fits a median imputer on the normal training reference and removes columns that have no observed training values. Original item timestamps can repeat; the loader preserves a chronology-derived item rank instead of inventing unique physical observation instants.

## Reviewed but not automatically acquired

| Candidate | Status and next step |
|---|---|
| Tennessee Eastman extended simulations, DOI 10.7910/DVN/6C3JR1 | Official API returned HTTP 403 and the landing page presented a bot-verification screen. No mirror was substituted. Recheck official access and license before acquisition. |
| SWaT / WADI | Official direct access was not established in this run. Prior access-request material exists; obtain current authorized terms from the upstream dataset provider. |
| HAI | Upstream README presents inconsistent CC BY-SA 4.0 / CC BY 4.0 statements. Hold acquisition/redistribution until the applicable release's terms are resolved. |
| SKAB | The reviewed repository declares GPL-3.0. It is not vendored into the permissively licensed toolkit; assess code and dataset terms separately before adding it. |

Future datasets must have an official source, explicit acquisition outcome, terms record, original hash, schema review, label-resolution declaration and a task-appropriate split. Public visibility alone is not a redistribution license.
