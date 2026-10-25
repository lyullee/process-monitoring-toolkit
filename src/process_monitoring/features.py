"""Causal window features with episode and gap boundaries."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.signal import periodogram
from .contracts import SignalBatch


@dataclass
class WindowFeatures:
    window: int = 1
    statistics: tuple[str, ...] = ("last",)
    max_gap_s: float | None = None

    def __post_init__(self):
        supported = {
            "last",
            "mean",
            "std",
            "min",
            "max",
            "rms",
            "slope",
            "range",
            "median",
            "spectral_entropy",
        }
        if self.window < 1 or not self.statistics or set(self.statistics) - supported:
            raise ValueError("positive window and supported statistics required")
        if self.max_gap_s is not None and self.max_gap_s <= 0:
            raise ValueError("max_gap_s must be positive")

    def transform(self, batch: SignalBatch):
        n, d = batch.values.shape
        if self.window == 1 and self.statistics == ("last",):
            return batch.values.copy(), batch.valid.all(axis=1)
        out = np.full((n, d * len(self.statistics)), np.nan)
        ok = np.zeros(n, dtype=bool)
        for i in range(self.window - 1, n):
            start = i + 1 - self.window
            if np.any(batch.episodes[start : i + 1] != batch.episodes[i]):
                continue
            if batch.modes is not None and np.any(
                batch.modes[start : i + 1] != batch.modes[i]
            ):
                continue
            if not batch.valid[start : i + 1].all():
                continue
            times = batch.time_s[start : i + 1]
            if self.max_gap_s is not None and (np.diff(times) > self.max_gap_s).any():
                continue
            a = batch.values[start : i + 1]
            columns = []
            for stat in self.statistics:
                if stat == "last":
                    v = a[-1]
                elif stat == "mean":
                    v = a.mean(axis=0)
                elif stat == "std":
                    v = a.std(axis=0)
                elif stat == "min":
                    v = a.min(axis=0)
                elif stat == "max":
                    v = a.max(axis=0)
                elif stat == "rms":
                    v = np.sqrt(np.mean(a * a, axis=0))
                elif stat == "range":
                    v = np.ptp(a, axis=0)
                elif stat == "median":
                    v = np.median(a, axis=0)
                elif stat == "slope":
                    dt = times - times.mean()
                    v = (dt[:, None] * a).sum(axis=0) / max(
                        float(dt @ dt), np.finfo(float).eps
                    )
                else:
                    _, power = periodogram(a, axis=0)
                    p = power / np.maximum(power.sum(axis=0), np.finfo(float).eps)
                    v = -(p * np.log(np.maximum(p, np.finfo(float).eps))).sum(axis=0)
                columns.append(v)
            out[i] = np.concatenate(columns)
            ok[i] = True
        return out, ok

    def names(self, channels):
        return tuple(f"{s}:{c}" for s in self.statistics for c in channels)


def sequence_windows(
    batch: SignalBatch, length: int, *, max_gap_s: float | None = None
):
    """Return completed sequences and their endpoint indices, without crossing runs."""
    if length < 2:
        raise ValueError("sequence length must be at least two")
    windows, endpoints = [], []
    for i in range(length - 1, len(batch.time_s)):
        start = i + 1 - length
        if not batch.valid[start : i + 1].all() or np.any(
            batch.episodes[start : i + 1] != batch.episodes[i]
        ):
            continue
        if batch.modes is not None and np.any(
            batch.modes[start : i + 1] != batch.modes[i]
        ):
            continue
        if (
            max_gap_s is not None
            and (np.diff(batch.time_s[start : i + 1]) > max_gap_s).any()
        ):
            continue
        windows.append(batch.values[start : i + 1])
        endpoints.append(i)
    return np.asarray(windows), np.asarray(endpoints, dtype=int)
