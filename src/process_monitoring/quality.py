"""Data integrity diagnostics with explicit freshness and flat-line semantics."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class QualityPolicy:
    maximum_age_s: float = 2.0
    flatline_samples: int = 10
    flatline_tolerance: float = 0.0

    def __post_init__(self):
        if (
            not np.isfinite([self.maximum_age_s, self.flatline_tolerance]).all()
            or self.maximum_age_s < 0
            or self.flatline_samples < 2
            or self.flatline_tolerance < 0
        ):
            raise ValueError("invalid quality policy")

    def inspect(self, batch, *, arrival_time_s=None):
        flags = []
        age = None
        if arrival_time_s is not None:
            arrival = np.broadcast_to(
                np.asarray(arrival_time_s, float), batch.time_s.shape
            )
            age = arrival - batch.time_s
        for i, time_s in enumerate(batch.time_s):
            row = []
            for j, channel in enumerate(batch.channels):
                reasons = []
                if not batch.valid[i, j]:
                    reasons.append("invalid_or_missing")
                if age is not None:
                    if not np.isfinite(age[i]) or age[i] < 0:
                        reasons.append("clock_inconsistent")
                    elif age[i] > self.maximum_age_s:
                        reasons.append("stale")
                start = i + 1 - self.flatline_samples
                if (
                    start >= 0
                    and batch.valid[start : i + 1, j].all()
                    and np.all(batch.episodes[start : i + 1] == batch.episodes[i])
                    and np.ptp(batch.values[start : i + 1, j])
                    <= self.flatline_tolerance
                ):
                    reasons.append("flatline_candidate_requires_process_context")
                row.append({"channel": channel, "reasons": reasons})
            flags.append({"time_s": float(time_s), "channels": row})
        return flags
