"""Bounded-history streaming with explicit per-stream temporal state."""

from __future__ import annotations
from collections import deque
import numpy as np
from .contracts import SignalBatch


class StreamingMonitor:
    """One instance per stream; reuse frozen model parameters, not stream state."""

    def __init__(self, monitor, *, max_gap_s=None):
        if not monitor.fitted or monitor.threshold is None:
            raise ValueError("a fitted, calibrated monitor is required")
        self.monitor = monitor
        self.max_gap_s = (
            max_gap_s
            if max_gap_s is not None
            else getattr(monitor.detector, "max_gap_s", None)
            or monitor.features.max_gap_s
        )
        if self.max_gap_s is not None and self.max_gap_s <= 0:
            raise ValueError("positive maximum gap required")
        self.history_size = (
            getattr(monitor.detector, "window", 1)
            if monitor.detector.sequence
            else monitor.features.window
        )
        self.last_time = None
        self.episode = None
        self.mode = None
        self.reset()

    def reset(self):
        self.rows = deque(maxlen=self.history_size)
        self.times = deque(maxlen=self.history_size)
        self.state = None
        self.positive = None
        self.negative = None
        self.position = 0
        self.filters = None

    def update(
        self, time_s, values, *, valid=None, episode=0, mode=None, origin="unspecified"
    ):
        if not np.isfinite(time_s) or (
            self.last_time is not None and time_s <= self.last_time
        ):
            raise ValueError("source times must strictly increase")
        boundary = (
            self.episode != episode
            or self.mode != mode
            or (
                self.last_time is not None
                and self.max_gap_s is not None
                and time_s - self.last_time > self.max_gap_s
            )
        )
        if boundary:
            self.reset()
        self.last_time, self.episode, self.mode = time_s, episode, mode
        row = np.asarray(values, float)
        if row.shape != (len(self.monitor.channels),):
            raise ValueError("stream channel count changed")
        mask = (
            np.isfinite(row)
            if valid is None
            else np.array(valid, dtype=bool, copy=True)
        )
        if mask.shape != row.shape:
            raise ValueError("valid mask mismatch")
        mask &= np.isfinite(row)
        if not mask.all():
            self.reset()
            return self._result(time_s, np.nan, origin, "invalid_measurement")
        self.rows.append(row.copy())
        self.times.append(float(time_s))
        if len(self.rows) < self.history_size:
            return self._result(time_s, np.nan, origin, "warmup")
        batch = SignalBatch(
            np.asarray(self.times),
            np.asarray(self.rows),
            self.monitor.channels,
            self.monitor.units,
            origin=origin,
        )
        detector = self.monitor.detector
        if detector.sequence:
            score = float(detector.score_batch(batch)[-1])
        else:
            x, ok = self.monitor.features.transform(batch)
            a = x[-1:]
            if not ok[-1]:
                return self._result(time_s, np.nan, origin, "unusable_window")
            if self.monitor.scaler is not None:
                a = self.monitor.scaler.transform(a)
            if detector.reset_per_segment:
                from .detectors.statistical import (
                    AccumulationDetector,
                    SeasonalResidualDetector,
                )
                from .detectors.temporal import ARIMADetector

                if isinstance(detector, AccumulationDetector):
                    z = (a[0] - detector.center) / detector.scale
                    if self.state is None:
                        self.state = np.zeros_like(z)
                        self.positive = np.zeros_like(z)
                        self.negative = np.zeros_like(z)
                    if detector.kind == "ewma":
                        self.state = (
                            detector.alpha * z + (1 - detector.alpha) * self.state
                        )
                        score = float(np.abs(self.state).max())
                    else:
                        self.positive = np.maximum(
                            0, self.positive + z - detector.allowance
                        )
                        self.negative = np.maximum(
                            0, self.negative - z - detector.allowance
                        )
                        score = float(np.maximum(self.positive, self.negative).max())
                elif isinstance(detector, SeasonalResidualDetector):
                    phase = (self.position + detector.phase_offset) % detector.period
                    score = float(
                        np.abs((a[0] - detector.template[phase]) / detector.scale).max()
                    )
                    self.position += 1
                elif isinstance(detector, ARIMADetector):
                    current = detector.models if self.filters is None else self.filters
                    self.filters = [m.extend(a[:, i]) for i, m in enumerate(current)]
                    score = max(
                        float(
                            np.abs(m.filter_results.standardized_forecasts_error[0, -1])
                        )
                        for m in self.filters
                    )
                else:
                    raise TypeError(
                        "custom sequential detector must define an explicit streaming adapter"
                    )
            else:
                score = float(detector.score_samples(a)[0])
        return self._result(time_s, score, origin, None)

    def _result(self, time_s, score, origin, reason):
        valid = bool(np.isfinite(score))
        return {
            "schema": "process-monitoring.stream-result.v1",
            "time_s": float(time_s),
            "score": score if valid else None,
            "threshold": float(self.monitor.threshold),
            "valid": valid,
            "alarm": bool(valid and score > self.monitor.threshold),
            "origin": origin,
            "reason": reason,
            "physical_control_actions": False,
        }
