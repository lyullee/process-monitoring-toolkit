"""Check real external Python contracts without calling remote explanation APIs."""

from __future__ import annotations
import hashlib, importlib.metadata, importlib.util, json, sys, urllib.request
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
from process_monitoring import SignalBatch, Monitor, create_detector
from process_monitoring.adapters import (
    ChannelMapping,
    from_h2station,
    from_lh2dt_observations,
    prism_frame,
    prism_tag_mappings,
    saga_payload,
    saga_sensor_request,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "artifacts/integration_packages"))
records = []


def check(name, function):
    try:
        details = function()
        records.append({"integration": name, "status": "passed", "details": details})
    except Exception as error:
        records.append(
            {
                "integration": name,
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
        )


def prism():
    from lh2_tno.telemetry import Frame, TagMapping, TelemetryNormalizer

    mappings = [
        ChannelMapping(
            "PT",
            "tank_pressure",
            "pressure",
            "MPa",
            "absolute",
            "tank_wall",
            component_id="tank_01",
        )
    ]
    frames = [
        {
            "time_s": i,
            "signals": {
                "PT": {
                    "value": 1 + i * 0.01,
                    "unit": "MPa",
                    "quality": "GOOD",
                    "time_s": i,
                }
            },
        }
        for i in range(3)
    ]
    batch = from_h2station(frames, mappings)
    source = Frame(
        **prism_frame(
            batch, 2, mappings, stream_id="contract", sequence=2, arrival_time_s=2.1
        )
    )
    mapping = tuple(TagMapping(**row) for row in prism_tag_mappings(mappings))
    normalized = TelemetryNormalizer(mapping, maximum_age_s=1).normalize(
        source, now_s=2.1
    )
    assert normalized["values"]["PT"]["value_si"] == 1020000
    return {
        "version": importlib.metadata.version("prism-risk"),
        "checks": [
            "Frame validation",
            "TagMapping validation",
            "TelemetryNormalizer SI parity",
        ],
        "live_service_called": False,
    }


def lh2dt():
    from lh2dt.data_pipeline import ObservationTable

    timestamps = tuple(
        datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=i)
        for i in range(3)
    )
    table = ObservationTable(
        time_s=np.arange(3, dtype=float),
        timestamps=timestamps,
        original_timestamp_strings=tuple(t.isoformat() for t in timestamps),
        values={"tank_pressure": np.array([1e5, 1.1e5, np.nan])},
        valid_masks={"tank_pressure": np.array([True, True, False])},
        quality_flags={"tank_pressure": ("GOOD", "GOOD", "BAD")},
        source_path="project_authored_contract_fixture",
    )
    batch = from_lh2dt_observations(table, ["tank_pressure"], ["Pa"])
    assert batch.valid[:, 0].tolist() == [True, True, False]
    return {
        "version": importlib.metadata.version("lh2dt_models"),
        "source_commit": "b2f276333c1b1793c39f25763703d196d36742ec",
        "checks": ["actual ObservationTable", "missing mask preserved"],
        "physical_simulation_validated": False,
    }


def saga():
    sha = "6eb94e00b146e18392e535d227f0c3e5ce1aca10"
    url = f"https://raw.githubusercontent.com/lyullee/saga-py/{sha}/python/saga/schemas.py"
    dest = ROOT / "artifacts/external_contracts/saga_schemas.py"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with urllib.request.urlopen(url, timeout=30) as response:
            dest.write_bytes(response.read())
    spec = importlib.util.spec_from_file_location("verified_saga_contracts", dest)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    batch = SignalBatch(
        np.arange(3, dtype=float),
        np.array([[1.0], [2.0], [10.0]]),
        ("PT",),
        ("Pa",),
        origin="synthetic",
    )
    result = Monitor(create_detector("bounds", upper=5)).fit(batch).score(batch)
    first = saga_payload(
        batch,
        2,
        result,
        station_id="demo",
        timestamp_iso="2026-10-25T00:00:00+00:00",
        equipment_id="tank",
    )
    module.DigitalTwinHazopRequest.model_validate(first)
    second = saga_sensor_request(batch, 2, result, sensor_id="PT")
    module.DigitalTwinSensorAssistantRequest.model_validate(second)
    return {
        "source_commit": sha,
        "source_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "checks": ["DigitalTwinHazopRequest", "DigitalTwinSensorAssistantRequest"],
        "live_llm_called": False,
    }


if __name__ == "__main__":
    check("PRISM", prism)
    check("lh2dt_models", lh2dt)
    check("SAGA-PY", saga)
    target = ROOT / "research/integration_contracts.json"
    target.write_text(
        json.dumps(
            {
                "schema": "process-monitoring.integration-contracts.v1",
                "checks": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(records, indent=2))
    raise SystemExit(1 if any(r["status"] != "passed" for r in records) else 0)
