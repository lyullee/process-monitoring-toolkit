"""Calibrated score fusion; each detector retains its own learning contract."""

from __future__ import annotations
import numpy as np
from .base import Detector, matrix


class ScoreEnsemble(Detector):
    def __init__(self, detectors, aggregation="mean"):
        if not detectors or aggregation not in {"mean", "max", "median"}:
            raise ValueError("invalid ensemble")
        if any(d.sequence for d in detectors):
            raise ValueError("feature-level ensemble accepts matrix detectors only")
        self.detectors, self.aggregation = detectors, aggregation
        self.training = (
            "labeled" if any(d.training == "labeled" for d in detectors) else "normal"
        )

    def fit(self, x, y=None):
        a = matrix(x, minimum_rows=3)
        self.normalizers = []
        for detector in self.detectors:
            detector.fit(a, y)
            score = detector.score_samples(a)
            center = np.median(score)
            scale = max(
                float(np.quantile(score, 0.75) - np.quantile(score, 0.25)), 1e-6
            )
            self.normalizers.append((center, scale))
        return self

    def score_samples(self, x):
        a = matrix(x)
        scores = np.stack(
            [
                (d.score_samples(a) - c) / s
                for d, (c, s) in zip(self.detectors, self.normalizers)
            ]
        )
        return getattr(np, self.aggregation)(scores, axis=0)
