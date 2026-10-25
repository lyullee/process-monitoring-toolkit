"""Lag-embedded PCA with explicit causal window boundaries."""

from __future__ import annotations
import numpy as np
from sklearn.preprocessing import StandardScaler
from .base import Detector
from .classical import PCADetector
from ..features import sequence_windows


class DynamicPCADetector(Detector):
    sequence = True

    def __init__(
        self, window=12, n_components=0.9, statistic="combined", max_gap_s=None
    ):
        if window < 2:
            raise ValueError("a lag window of at least two observations is required")
        self.window, self.n_components, self.statistic, self.max_gap_s = (
            window,
            n_components,
            statistic,
            max_gap_s,
        )

    def fit(self, x, y=None):
        raise ValueError("use Monitor.fit or fit_batch")

    def score_samples(self, x):
        raise ValueError("use Monitor.score or score_batch")

    def fit_batch(self, batch, labels=None):
        windows, indices = sequence_windows(
            batch, self.window, max_gap_s=self.max_gap_s
        )
        if len(indices) < 3:
            raise ValueError("at least three complete training windows required")
        values = windows.reshape(len(windows), -1)
        self.scaler = StandardScaler().fit(values)
        self.model = PCADetector(self.n_components, self.statistic).fit(
            self.scaler.transform(values)
        )
        return self

    def score_batch(self, batch):
        windows, indices = sequence_windows(
            batch, self.window, max_gap_s=self.max_gap_s
        )
        score = np.full(len(batch.time_s), np.nan)
        if len(indices):
            score[indices] = self.model.score_samples(
                self.scaler.transform(windows.reshape(len(windows), -1))
            )
        return score
