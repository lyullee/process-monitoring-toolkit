"""Local archive loaders; original data never becomes package data."""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import zipfile
import hashlib
import json
import numpy as np
import pandas as pd
from .contracts import SignalBatch


@dataclass
class ProcessDataset:
    batch: SignalBatch
    labels: np.ndarray | None = None
    targets: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)


def _archive(root, name):
    path = Path(root) / name / "source.zip"
    if not path.exists():
        raise FileNotFoundError(f"Acquire the declared dataset first: {path}")
    manifest_path = path.parent / "manifest.json"
    if not manifest_path.exists():
        raise ValueError("dataset acquisition manifest is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "downloaded_verified":
        raise ValueError("dataset acquisition is not verified")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != manifest.get("sha256"):
        raise ValueError("dataset archive no longer matches its acquisition hash")
    return zipfile.ZipFile(path)


def load_hydraulic(
    root,
    *,
    channels=None,
    statistics=("mean", "std", "min", "max"),
    target="all",
    stable_only=False,
):
    """One row per complete 60 s experiment, not pointwise failure timing.

    Virtual efficiency channels and condition labels are excluded by default.
    Features summarize each completed cycle; they are unavailable mid-cycle.
    """
    channels = channels or tuple(
        [f"PS{i}" for i in range(1, 7)]
        + ["EPS1", "FS1", "FS2"]
        + [f"TS{i}" for i in range(1, 5)]
        + ["VS1"]
    )
    functions = {
        "mean": lambda a: a.mean(axis=1),
        "std": lambda a: a.std(axis=1),
        "min": lambda a: a.min(axis=1),
        "max": lambda a: a.max(axis=1),
        "rms": lambda a: np.sqrt((a * a).mean(axis=1)),
    }
    if set(statistics) - set(functions):
        raise ValueError("unknown cycle feature")
    columns = []
    names = []
    with _archive(root, "hydraulic") as z:
        profile = np.loadtxt(z.open("profile.txt"))
        for channel in channels:
            if channel in {"profile", "CE", "CP", "SE"}:
                raise ValueError(
                    "default experimental loader excludes targets and virtual efficiency channels"
                )
            a = np.loadtxt(z.open(channel + ".txt"))
            for stat in statistics:
                columns.append(functions[stat](a))
                names.append(channel + ":" + stat)
    nominal = np.array([100, 100, 0, 130])
    fault = profile[:, :4] != nominal
    choices = {"cooler": 0, "valve": 1, "pump": 2, "accumulator": 3}
    labels = (
        fault.any(axis=1).astype(int)
        if target == "all"
        else fault[:, choices[target]].astype(int)
    )
    keep = profile[:, 4] == 0 if stable_only else np.ones(len(profile), bool)
    indices = np.flatnonzero(keep)
    metadata = {
        "dataset": "hydraulic",
        "time_basis": "experiment_index_scaled_by_60_s_not_verified_wall_clock",
        "label_resolution": "whole_cycle",
        "target": target,
        "stable_only": stable_only,
        "virtual_channels_excluded": True,
        "normal_cycles": int((labels[keep] == 0).sum()),
    }
    batch = SignalBatch(
        indices.astype(float) * 60,
        np.stack(columns, axis=1)[keep],
        tuple(names),
        episodes=indices,
        origin="experimental_cycle_features",
        metadata=metadata,
    )
    return ProcessDataset(
        batch, labels[keep], {k: profile[keep, i] for k, i in choices.items()}, metadata
    )


def load_hydraulic_trace(root, *, channels=("PS1", "FS1", "TS1"), cycle_indices=None):
    """Resample within a cycle to 1 Hz means; never interpolate between cycles."""
    with _archive(root, "hydraulic") as z:
        profile = np.loadtxt(z.open("profile.txt"))
        selected = (
            np.arange(len(profile))
            if cycle_indices is None
            else np.asarray(cycle_indices, dtype=int)
        )
        arrays = []
        for channel in channels:
            a = np.loadtxt(z.open(channel + ".txt"))[selected]
            if a.shape[1] % 60:
                raise ValueError("sensor samples do not cover the declared 60 s cycle")
            arrays.append(a.reshape(len(selected), 60, -1).mean(axis=2).reshape(-1))
    labels = np.repeat(
        (profile[selected, :4] != [100, 100, 0, 130]).any(axis=1).astype(int), 60
    )
    ep = np.repeat(selected, 60)
    n = len(ep)
    batch = SignalBatch(
        np.arange(n, dtype=float),
        np.stack(arrays, axis=1),
        tuple(channels),
        episodes=ep,
        origin="experimental_cycle_resampled",
        metadata={
            "sample_interval_s": 1,
            "label_resolution": "whole_cycle",
            "across_cycle_clock": "constructed",
        },
    )
    return ProcessDataset(batch, labels, metadata=dict(batch.metadata))


METRO_EVENTS = [
    ("2020-04-18 00:00:00", "2020-04-18 23:59:00"),
    ("2020-05-29 23:30:00", "2020-05-30 06:00:00"),
    ("2020-06-05 10:00:00", "2020-06-07 14:30:00"),
    ("2020-07-15 14:30:00", "2020-07-15 19:00:00"),
]


def load_metropt3(root, *, stride=1, channels=None):
    if stride < 1:
        raise ValueError("stride must be positive")
    with _archive(root, "metropt3") as z:
        frame = pd.read_csv(z.open("MetroPT3(AirCompressor).csv"))
    frame = frame.iloc[::stride].copy()
    stamps = pd.to_datetime(frame["timestamp"])
    if stamps.duplicated().any() or not stamps.is_monotonic_increasing:
        raise ValueError(
            "review duplicate/nonmonotonic source timestamps before loading"
        )
    channels = tuple(
        channels
        or [
            c for c in frame.columns if c != "timestamp" and not c.startswith("Unnamed")
        ]
    )
    elapsed = (stamps - stamps.iloc[0]).dt.total_seconds().to_numpy()
    labels = np.zeros(len(frame), dtype=int)
    for start, end in METRO_EVENTS:
        labels |= (
            ((stamps >= pd.Timestamp(start)) & (stamps <= pd.Timestamp(end)))
            .to_numpy()
            .astype(int)
        )
    metadata = {
        "dataset": "metropt3",
        "source_timezone": "unspecified",
        "first_timestamp": str(stamps.iloc[0]),
        "last_timestamp": str(stamps.iloc[-1]),
        "sampling_interval_median_s": float(np.median(np.diff(elapsed))),
        "stride": stride,
        "label_resolution": "maintenance_report_interval",
        "outside_report_intervals": "not_reported_fault_not_proven_normal",
        "reported_events": [list(e) for e in METRO_EVENTS],
    }
    batch = SignalBatch(
        elapsed,
        frame[list(channels)].to_numpy(dtype=float),
        channels,
        origin="historian_measured",
        metadata=metadata,
    )
    return ProcessDataset(batch, labels, metadata=metadata)


def load_gas_turbine(root, *, years=(2011, 2012, 2013, 2014, 2015)):
    parts = []
    episodes = []
    with _archive(root, "gas_turbine") as z:
        for year in years:
            part = pd.read_csv(z.open(f"gt_{year}.csv"))
            parts.append(part)
            episodes.extend([year] * len(part))
    frame = pd.concat(parts, ignore_index=True)
    metadata = {
        "dataset": "gas_turbine",
        "label_resolution": "none",
        "time_basis": "ordered_hourly_records_gaps_unknown",
        "years": list(years),
        "unit_ambiguity": "CDP reported unit/value scale requires review before thermodynamic use",
    }
    return ProcessDataset(
        SignalBatch(
            np.arange(len(frame), dtype=float) * 3600,
            frame.to_numpy(),
            tuple(frame.columns),
            episodes=np.asarray(episodes),
            origin="measured_hourly_aggregate",
            metadata=metadata,
        ),
        metadata=metadata,
    )


def load_ai4i(root):
    with _archive(root, "ai4i") as z:
        frame = pd.read_csv(z.open("ai4i2020.csv"), encoding="utf-8-sig")
    channels = (
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    )
    metadata = {
        "dataset": "ai4i",
        "origin": "synthetic",
        "time_basis": "record_index_not_physical_elapsed_time",
        "feature_exclusions": [
            "UDI",
            "Product ID",
            "Machine failure",
            "TWF",
            "HDF",
            "PWF",
            "OSF",
            "RNF",
        ],
    }
    return ProcessDataset(
        SignalBatch(
            np.arange(len(frame), dtype=float),
            frame[list(channels)].to_numpy(),
            channels,
            episodes=np.arange(len(frame)),
            origin="synthetic",
            metadata=metadata,
        ),
        frame["Machine failure"].to_numpy(dtype=int),
        {c: frame[c].to_numpy() for c in ["TWF", "HDF", "PWF", "OSF", "RNF"]},
        metadata,
    )


def load_secom(root):
    with _archive(root, "secom") as z:
        x = np.loadtxt(z.open("secom.data"))
        label_rows = z.read("secom_labels.data").decode().splitlines()
    labels = np.array([int(row.split()[0]) for row in label_rows])
    stamps = pd.to_datetime([row.split('"')[1] for row in label_rows], dayfirst=True)
    order = np.argsort(stamps, kind="stable")
    x = x[order]
    labels = labels[order]
    metadata = {
        "dataset": "secom",
        "time_basis": "manufactured_item_chronological_rank",
        "missing_values": "preserved",
        "original_timestamps_nonunique": bool(stamps.duplicated().any()),
        "original_row_order": order.tolist(),
    }
    return ProcessDataset(
        SignalBatch(
            np.arange(len(x), dtype=float),
            x,
            tuple(f"sensor_{i:03d}" for i in range(x.shape[1])),
            episodes=np.arange(len(x)),
            origin="manufacturing_measured",
            metadata=metadata,
        ),
        (labels == 1).astype(int),
        metadata=metadata,
    )


def load_water_treatment(root):
    with _archive(root, "water_treatment") as z:
        frame = pd.read_csv(z.open("water-treatment.data"), header=None, na_values="?")
    stamps = pd.to_datetime(frame.iloc[:, 0].str.removeprefix("D-"), format="%d/%m/%y")
    order = np.argsort(stamps, kind="stable")
    frame = frame.iloc[order]
    stamps = stamps.iloc[order]
    if stamps.duplicated().any():
        raise ValueError("review repeated daily observations")
    elapsed = (stamps - stamps.iloc[0]).dt.total_seconds().to_numpy()
    metadata = {
        "dataset": "water_treatment",
        "label_resolution": "none_in_distributed_rows",
        "missing_values": "preserved",
        "sampling": "daily_with_gaps",
    }
    return ProcessDataset(
        SignalBatch(
            elapsed,
            frame.iloc[:, 1:].to_numpy(dtype=float),
            tuple(f"process_{i:02d}" for i in range(1, frame.shape[1])),
            origin="measured_daily",
            metadata=metadata,
        ),
        metadata=metadata,
    )


def load_csv(
    path,
    *,
    channels,
    time_column,
    units=(),
    label_column=None,
    episode_column=None,
    mode_column=None,
    origin="user_declared",
):
    channels = tuple(channels)
    protected = {
        c
        for c in [time_column, label_column, episode_column, mode_column]
        if c is not None
    }
    if protected & set(channels):
        raise ValueError(
            "time, label, episode and mode columns must not be measurement features"
        )
    frame = pd.read_csv(path)
    raw = frame[time_column]
    if pd.api.types.is_numeric_dtype(raw):
        time_s = raw.to_numpy(dtype=float)
    else:
        stamps = pd.to_datetime(raw)
        time_s = (stamps - stamps.iloc[0]).dt.total_seconds().to_numpy()
    batch = SignalBatch(
        time_s,
        frame[list(channels)].to_numpy(dtype=float),
        channels,
        tuple(units),
        episodes=None if episode_column is None else frame[episode_column].to_numpy(),
        modes=None if mode_column is None else frame[mode_column].to_numpy(),
        origin=origin,
    )
    return ProcessDataset(
        batch, None if label_column is None else frame[label_column].to_numpy()
    )
