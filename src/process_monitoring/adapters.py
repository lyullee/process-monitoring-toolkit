"""Explicit adapters for independent process and explanation projects."""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
import numpy as np
from .contracts import SignalBatch


@dataclass(frozen=True)
class ChannelMapping:
    source: str
    target: str
    quantity: str
    unit: str
    pressure_basis: str | None = None
    sensor_location: str | None = None
    maximum_age_s: float = 1.0
    component_id: str | None = None


def to_si(value, unit, *, quantity, pressure_basis=None, ambient_pressure_pa=None):
    conversions = {
        "Pa": (1, 0),
        "kPa": (1e3, 0),
        "MPa": (1e6, 0),
        "bar": (1e5, 0),
        "mbar": (100, 0),
        "K": (1, 0),
        "degC": (1, 273.15),
        "°C": (1, 273.15),
        "kg/s": (1, 0),
        "g/s": (0.001, 0),
        "1": (1, 0),
        "bool": (1, 0),
        "%": (0.01, 0),
        "vol%": (0.01, 0),
        "vol%_H2": (0.01, 0),
        "m3/s": (1, 0),
        "l/min": (1 / 60000, 0),
        "A": (1, 0),
        "W": (1, 0),
        "kW": (1e3, 0),
    }
    allowed = {
        "pressure": {"Pa", "kPa", "MPa", "bar", "mbar"},
        "differential_pressure": {"Pa", "kPa", "MPa", "bar", "mbar"},
        "temperature": {"K", "degC", "°C"},
        "mass_flow": {"kg/s", "g/s"},
        "hydrogen_fraction": {"1", "%", "vol%", "vol%_H2"},
        "level_fraction": {"1", "%"},
        "volume_flow": {"m3/s", "l/min"},
        "current": {"A"},
        "power": {"W", "kW"},
        "value": {"1", "bool"},
    }
    if unit not in conversions or unit not in allowed.get(quantity, set()):
        raise ValueError("unresolved quantity/unit conversion")
    scale, offset = conversions[unit]
    out = np.asarray(value, float) * scale + offset
    if quantity == "pressure":
        if pressure_basis not in {"absolute", "gauge"}:
            raise ValueError("absolute or gauge pressure basis required")
        if pressure_basis == "gauge":
            if (
                ambient_pressure_pa is None
                or not np.isfinite(ambient_pressure_pa)
                or ambient_pressure_pa <= 0
            ):
                raise ValueError(
                    "gauge pressure conversion requires measured/declared ambient absolute pressure"
                )
            out = out + ambient_pressure_pa
    if quantity in {"pressure", "temperature"} and np.any(out <= 0):
        raise ValueError("nonpositive absolute state")
    if quantity in {"hydrogen_fraction", "level_fraction"} and np.any(
        (out < 0) | (out > 1)
    ):
        raise ValueError("fraction out of bounds")
    return out


_UNIT_SI = {
    "pressure": "Pa",
    "differential_pressure": "Pa",
    "temperature": "K",
    "mass_flow": "kg/s",
    "hydrogen_fraction": "1",
    "level_fraction": "1",
    "volume_flow": "m3/s",
    "current": "A",
    "power": "W",
    "value": "1",
}


def from_h2station(frames, mappings, *, ambient_pressure_pa=None):
    """Read only observed signal values; injected-fault metadata is not a feature."""
    times = []
    rows = []
    valid = []
    modes = []
    for frame in frames:
        snapshot = frame.get("hazop", frame)
        signals = snapshot.get("signals", {})
        time_s = frame.get("time_s", snapshot.get("time_s"))
        if time_s is None:
            raise ValueError("source simulation time is required")
        row = []
        mask = []
        for mapping in mappings:
            signal = signals.get(mapping.source, {})
            unit = signal.get("unit")
            if unit is not None and unit != mapping.unit:
                raise ValueError("unexpected source unit")
            value = signal.get("value")
            good = (
                signal.get("quality") == "GOOD"
                and isinstance(value, (int, float))
                and np.isfinite(value)
            )
            observed_time = signal.get("time_s")
            if observed_time is not None and (
                not np.isfinite(observed_time)
                or observed_time > time_s
                or time_s - observed_time > mapping.maximum_age_s
            ):
                good = False
            row.append(
                float(
                    to_si(
                        value,
                        mapping.unit,
                        quantity=mapping.quantity,
                        pressure_basis=mapping.pressure_basis,
                        ambient_pressure_pa=ambient_pressure_pa,
                    )
                )
                if good
                else np.nan
            )
            mask.append(good)
        times.append(time_s)
        rows.append(row)
        valid.append(mask)
        # Only a declared observed mode can be used. Simulation truth flags
        # such as station.scenario_active are intentionally not copied.
        modes.append(frame.get("observed_operating_mode", "UNSPECIFIED"))
    return SignalBatch(
        np.asarray(times),
        np.asarray(rows),
        tuple(m.target for m in mappings),
        tuple(_UNIT_SI[m.quantity] for m in mappings),
        np.asarray(valid),
        modes=np.asarray(modes),
        origin="model_prediction",
        metadata={"adapter": "h2station", "fault_truth_excluded": True},
    )


def from_lh2dt_observations(table, channels, units):
    """Consume the public ObservationTable protocol without importing its solver."""
    values = np.column_stack([table.values[c] for c in channels])
    masks = np.column_stack([table.valid_masks[c] for c in channels])
    return SignalBatch(
        np.asarray(table.time_s),
        values,
        tuple(channels),
        tuple(units),
        masks,
        origin="historian_measured",
        metadata={"adapter": "lh2dt_observation_table"},
    )


def prism_frame(
    batch, index, mappings, *, stream_id, sequence, arrival_time_s, origin=None
):
    if origin is None:
        origin = batch.origin
    allowed = {
        "historian_measured",
        "figure_digitized",
        "video_recovered",
        "reconstructed",
        "model_prediction",
        "synthetic",
    }
    if origin not in allowed:
        raise ValueError("explicit PRISM origin required")
    source = float(batch.time_s[index])
    if not np.isfinite(arrival_time_s) or arrival_time_s < source:
        raise ValueError("arrival time must use the same clock and follow source time")
    values = {}
    for mapping in mappings:
        column = batch.channels.index(mapping.target)
        if not batch.valid[index, column]:
            raise ValueError(
                "invalid measurements cannot enter a valid-only PRISM frame"
            )
        if not batch.units or batch.units[column] != _UNIT_SI[mapping.quantity]:
            raise ValueError(
                "PRISM frame export requires explicitly normalized SI input"
            )
        values[mapping.source] = {
            "value": float(batch.values[index, column]),
            "unit": batch.units[column],
            "quality": "valid",
        }
    return {
        "stream_id": stream_id,
        "sequence": sequence,
        "source_time_s": source,
        "arrival_time_s": float(arrival_time_s),
        "origin": origin,
        "values": values,
    }


def prism_tag_mappings(mappings):
    """Produce SI-valued TagMapping dictionaries for the exported frames."""
    output = []
    for mapping in mappings:
        if not mapping.sensor_location or not mapping.component_id:
            raise ValueError(
                "PRISM requires explicit component identity and sensor location"
            )
        output.append(
            {
                "tag": mapping.source,
                "component_id": mapping.component_id,
                "quantity": mapping.quantity,
                "source_unit": _UNIT_SI[mapping.quantity],
                "sensor_location": mapping.sensor_location,
                "pressure_basis": "absolute"
                if mapping.quantity == "pressure"
                else None,
            }
        )
    return output


def saga_payload(batch, index, result, *, station_id, timestamp_iso, equipment_id):
    timestamp = datetime.fromisoformat(timestamp_iso.replace("Z", "+00:00"))
    if timestamp.tzinfo is None:
        raise ValueError("SAGA requests require an explicit timestamp timezone")
    readings = [
        {
            "tagId": channel,
            "value": float(batch.values[index, i]) if batch.valid[index, i] else None,
            "unit": batch.units[i] if batch.units else "",
            "quality": "GOOD" if batch.valid[index, i] else "BAD",
            "timestamp": timestamp_iso,
            "equipmentId": equipment_id,
        }
        for i, channel in enumerate(batch.channels)
    ]
    return {
        "stationId": station_id,
        "readings": readings,
        "condition": "Process monitoring advisory",
        "impactResults": [],
        "interpret": False,
        "generateSop": False,
        "monitoringEvidence": {
            "score": float(result.scores[index]) if result.valid[index] else None,
            "threshold": result.threshold,
            "alarm": bool(result.alarms[index]),
            "detector": result.detector,
            "origin": batch.origin,
            "physicalControlActions": False,
        },
    }


def saga_sensor_request(
    batch,
    index,
    result,
    *,
    sensor_id,
    question="",
    provider="service_hub",
    language="ko",
):
    """Request for /api/integrations/digital-twin/sensor; explanation only."""
    if provider not in {"service_hub", "groq"} or language not in {"ko", "en"}:
        raise ValueError("unsupported provider or output language")
    if not sensor_id or len(sensor_id) > 40 or len(question) > 1200:
        raise ValueError("SAGA field length exceeded")
    values = {
        channel: {
            "value": float(batch.values[index, i]) if batch.valid[index, i] else None,
            "unit": batch.units[i] if batch.units else "",
            "valid": bool(batch.valid[index, i]),
        }
        for i, channel in enumerate(batch.channels)
    }
    return {
        "sensor_id": sensor_id,
        "question": question,
        "request_kind": "automatic_analysis",
        "provider": provider,
        "language": language,
        "max_tokens": 1200,
        "context": {
            "measurements": values,
            "time_s": float(batch.time_s[index]),
            "origin": batch.origin,
            "monitoring_result": {
                "score": float(result.scores[index]) if result.valid[index] else None,
                "threshold": float(result.threshold),
                "valid": bool(result.valid[index]),
                "alarm": bool(result.alarms[index]),
                "detector": result.detector,
            },
            "scope": "Explain supplied monitoring evidence; fault causes are candidates requiring verification.",
            "physical_control_actions": False,
        },
    }


def from_psa_trace(
    path,
    *,
    channels,
    time_column="time_s",
    step_column=None,
    cycle_column=None,
    units=(),
):
    from .datasets import load_csv

    return load_csv(
        path,
        channels=channels,
        time_column=time_column,
        mode_column=step_column,
        episode_column=cycle_column,
        units=units,
        origin="model_prediction",
    ).batch
