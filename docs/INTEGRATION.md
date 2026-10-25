# Existing project integration

## Boundary design

The toolkit owns signal normalization, reference fitting, scores and monitoring events. External projects own their process solvers, observation records, consequence calculations and explanation services. No external repository is copied into the public toolkit. Connect through typed objects or explicitly versioned JSON/CSV contracts.

The common clock must be declared. Simulation seconds, historian time, wall-clock arrival time and UTC instants must not be silently interchanged. Record physical quantity and pressure basis before normalization. An advisory monitoring result does not create a release history, accident frequency or actuator command.

## hydrogen-station-sim

`from_h2station(frames, mappings, ambient_pressure_pa=...)` reads selected `signals` from either a flat HAZOP snapshot or a frame's `hazop` field. It exports numerical values, source quality and explicit SI units. Non-GOOD, nonfinite, future-dated or excessively old readings are invalid. `ChannelMapping.maximum_age_s` controls age acceptance when a signal source time is available.

```python
from process_monitoring.adapters import ChannelMapping, from_h2station
mappings = [ChannelMapping(
    source="PT-EXAMPLE", target="storage_pressure", quantity="pressure",
    unit="MPa", pressure_basis="absolute", sensor_location="tank_wall",
    component_id="storage_01", maximum_age_s=1.0,
)]
batch = from_h2station(frames, mappings)
```

The adapter excludes fault schedules, active-fault truth and fault-revealing origin names from model inputs. Only `observed_operating_mode` is copied as optional operating context. The source's `station.scenario_active` flag and injected thermal-event indicators are not legitimate features for a blind detector.

The reviewed source has 82 HAZOP tags and virtual gas-detector proxies. This toolkit does not convert those proxies into physical measurements. The adapter's origin is `model_prediction`. Existing HAZOP logic remains a separate reference comparator; some simulation rules use injected-scenario qualification and are not independent fault detectors.

Contract basis: [source commit 9f8fa941](https://github.com/lyullee/hydrogen-station-sim/tree/9f8fa941c611abc092a10516a09e31ec2908c1d6).

## lh2dt_models

`from_lh2dt_observations(table, channels, units)` accepts the public `ObservationTable` protocol: `time_s`, named `values`, and named `valid_masks`. The adapter preserves missing measurements and keeps observations separate from predicted process state. Units must describe the already normalized quantities in the observation table.

For physical residuals, run the selected external forward model with declared parameters and boundaries. Align the predicted indication with observed channels, account for sensor response/measurement location, and call `predicted_measurement_residual`. Keep the external model's uncertainty and applicability record with the monitoring result.

The current contract check uses actual `lh2dt_models` 0.1.2 objects from commit `b2f276333c1b1793c39f25763703d196d36742ec`. PyPI served only 0.1.1 during setup; source 0.1.2 was installed into an ignored integration test target using an exact Git revision. Do not assume a source version exists on a public package index.

## PRISM

Export SI-valued data using `prism_frame`, and construct matching mappings using `prism_tag_mappings`. Sensor location and component identity are explicit and distinct from the canonical channel name.

```python
from process_monitoring.adapters import prism_frame, prism_tag_mappings
frame = prism_frame(
    batch, index=0, mappings=mappings, stream_id="storage_01",
    sequence=1, arrival_time_s=float(batch.time_s[0]) + 0.1,
)
mapping_records = prism_tag_mappings(mappings)
```

The receiving `lh2_tno.telemetry.Frame`, `TagMapping`, and `TelemetryNormalizer` contracts are checked against PRISM 0.6.8. Gauge-to-absolute conversion must happen before the SI-valued frame is exported. The source and arrival times must share a clock. Invalid measurements cannot be exported as valid signals.

A new anomaly can nominate a HAZOP deviation for investigation. It does not identify a leak opening, prove a release state, or estimate annual initiating frequency. PRISM's qualified release provider and frequency contracts remain separate.

## SAGA-PY

Two distinct payloads are provided:

| Function | Target | Purpose |
|---|---|---|
| `saga_payload` | `/api/digital-twin/hazop/evaluate` | Existing numeric HAZOP evaluation request; additional monitoring evidence is carried as explicit context |
| `saga_sensor_request` | `/api/integrations/digital-twin/sensor` | Explain a selected sensor's measurements and the supplied monitoring result |

The sensor request is the intended route for explaining new learned-detector evidence. It retains validity, score, threshold, detector identity, source origin and the restriction that causes remain candidates. The toolkit does not make an HTTP call automatically. The caller selects an authorized service and provider.

The reviewed station source's optional deterministic HAZOP cross-check defaults to `/api/digital-twin/hazop/direct`, while the reviewed SAGA source removed that route. Update the connecting application or explicitly configure its target before a live test. The general one-pass chat routes are separate from this discrepancy.

Actual `DigitalTwinHazopRequest` and `DigitalTwinSensorAssistantRequest` schema validation uses SAGA commit `6eb94e00b146e18392e535d227f0c3e5ce1aca10`. No LLM generation, remote posting or operator-effectiveness evaluation is performed by that contract check.

## PSA-Dyna

`from_psa_trace(path, channels=..., time_column="time_s", step_column="slot", cycle_column="cycle", units=...)` consumes the exported trace boundary. The reviewed runner writes `cycle`, `slot` and cumulative physical `time_s` in `last_cycle_trace.csv`.

Select only physically observed/observable signals for the target application. Bed loading and other internal solver states may be useful simulation truth, but must not be represented as measured instrument data. Retain the operating slot as context; do not combine different PSA phases into one undifferentiated normal reference.

The external solver's numerical, material-domain, cyclic-state and training-eligibility gates must be checked before traces become a machine-learning dataset. A simulation completing is not sufficient to declare a trace physically representative. The toolkit adapter does not override the external release gates.

## Dependency environments

Core integration uses Python objects and JSON, so services can retain separate environments. The recorded core verification environment is not an assertion that every external solver's dependencies can be installed together. For example, the reviewed station package caps SciPy below 1.16, while the latest verification environment uses a newer release. Resolve the full dependency intersection or keep solver and monitoring processes separate.

## Reproduce the external contract checks

```powershell
.venv\Scripts\python -m pip install pydantic
.venv\Scripts\python -m pip install --no-deps --target artifacts/integration_packages "prism-risk==0.6.8" "lh2dt_models @ git+https://github.com/lyullee/lh2dt_models.git@b2f276333c1b1793c39f25763703d196d36742ec"
.venv\Scripts\python scripts/check_external_contracts.py
```

The script retrieves the pinned public SAGA schema into ignored artifacts and records its hash. External packages and source snapshots are not shipped in the project release. Results are in `research/integration_contracts.json`. Contract validation, a live service exchange, and end-to-end process performance are separate evidence levels.
