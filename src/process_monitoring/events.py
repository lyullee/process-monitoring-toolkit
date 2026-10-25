"""Elapsed-time alarm persistence and recovery with explicit quality handling."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class AlarmPolicy:
    trigger: float
    reset: float
    persistence_s: float = 0.0
    recovery_s: float = 0.0
    max_gap_s: float | None = None
    latch: bool = False

    def __post_init__(self):
        if (
            not np.isfinite(
                [self.trigger, self.reset, self.persistence_s, self.recovery_s]
            ).all()
            or self.reset > self.trigger
            or min(self.persistence_s, self.recovery_s) < 0
        ):
            raise ValueError(
                "finite ordered thresholds and nonnegative durations required"
            )
        self.last = None
        self.since = None
        self.clear_since = None
        self.active = False

    def update(self, time_s, score, *, valid=True, reset_requested=False):
        if not np.isfinite(time_s) or (self.last is not None and time_s <= self.last):
            raise ValueError("timestamps must strictly increase")
        gap = (
            self.last is not None
            and self.max_gap_s is not None
            and time_s - self.last > self.max_gap_s
        )
        self.last = time_s
        if gap:
            self.since = self.clear_since = None
        if not valid or not np.isfinite(score):
            self.since = self.clear_since = None
            return {"time_s": time_s, "state": "UNKNOWN", "active": self.active}
        if score > self.trigger:
            self.clear_since = None
            if self.since is None:
                self.since = time_s
            if time_s - self.since >= self.persistence_s:
                self.active = True
        else:
            self.since = None
            if score <= self.reset:
                if self.clear_since is None:
                    self.clear_since = time_s
                if time_s - self.clear_since >= self.recovery_s and (
                    not self.latch or reset_requested
                ):
                    self.active = False
            else:
                self.clear_since = None
        state = (
            "ALARM"
            if self.active
            else "PENDING"
            if self.since is not None
            else "NORMAL"
        )
        return {"time_s": time_s, "state": state, "active": self.active}
