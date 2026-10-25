"""Public data contracts; unknown measurements remain distinguishable from normal."""

from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from typing import Any
import numpy as np


@dataclass(frozen=True)
class SignalBatch:
    """Rows are ordered samples; columns are explicitly named measurements.

    Time is elapsed seconds in a declared clock. A batch may contain gaps, but
    its clock must strictly increase. Independent experiments use episode IDs.
    Labels belong in evaluation objects, never in the measurement matrix.
    """

    time_s: np.ndarray
    values: np.ndarray
    channels: tuple[str, ...]
    units: tuple[str, ...] = ()
    valid: np.ndarray | None = None
    episodes: np.ndarray | None = None
    modes: np.ndarray | None = None
    origin: str = "unspecified"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        x = np.array(self.values, dtype=float, copy=True)
        t = np.array(self.time_s, dtype=float, copy=True)
        if x.ndim != 2 or t.ndim != 1 or len(t) != len(x) or len(x) == 0:
            raise ValueError("expected nonempty values[n, d] and time_s[n]")
        if not np.isfinite(t).all() or (np.diff(t) <= 0).any():
            raise ValueError("time_s must be finite and strictly increasing")
        channels, units = tuple(self.channels), tuple(self.units)
        if (
            len(channels) != x.shape[1]
            or len(set(channels)) != x.shape[1]
            or any(not isinstance(c, str) or not c for c in channels)
        ):
            raise ValueError("unique channel names must match the measurement columns")
        if self.units and len(self.units) != x.shape[1]:
            raise ValueError("units must match channels")
        v = (
            np.isfinite(x)
            if self.valid is None
            else np.array(self.valid, dtype=bool, copy=True)
        )
        if v.shape != x.shape:
            raise ValueError("valid mask shape does not match values")
        v &= np.isfinite(x)
        ep = (
            np.zeros(len(x), dtype=int)
            if self.episodes is None
            else np.array(self.episodes, copy=True)
        )
        modes = None if self.modes is None else np.array(self.modes, copy=True)
        if ep.shape != t.shape or (modes is not None and modes.shape != t.shape):
            raise ValueError("episode and mode vectors must match rows")
        for a in [t, x, v, ep] + ([] if modes is None else [modes]):
            a.setflags(write=False)
        object.__setattr__(self, "time_s", t)
        object.__setattr__(self, "values", x)
        object.__setattr__(self, "valid", v)
        object.__setattr__(self, "episodes", ep)
        object.__setattr__(self, "modes", modes)
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "metadata", deepcopy(self.metadata))

    def subset(self, indices):
        return SignalBatch(
            self.time_s[indices],
            self.values[indices],
            self.channels,
            self.units,
            self.valid[indices],
            self.episodes[indices],
            None if self.modes is None else self.modes[indices],
            self.origin,
            dict(self.metadata),
        )


@dataclass(frozen=True)
class DetectionResult:
    time_s: np.ndarray
    scores: np.ndarray
    alarms: np.ndarray
    valid: np.ndarray
    threshold: float
    detector: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return {
            "schema": "process-monitoring.detection.v1",
            "time_s": self.time_s.tolist(),
            "scores": [float(s) if np.isfinite(s) else None for s in self.scores],
            "alarms": self.alarms.tolist(),
            "valid": self.valid.tolist(),
            "threshold": float(self.threshold),
            "detector": self.detector,
            "metadata": self.metadata,
        }
