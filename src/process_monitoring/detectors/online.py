"""Incremental normal-reference models; updates are explicit and invalidate calibration."""

from __future__ import annotations
from .base import Detector, matrix
from .classical import PCADetector


class IncrementalPCADetector(PCADetector):
    def __init__(self, n_components=2, batch_size=None, statistic="combined"):
        super().__init__(n_components=n_components, statistic=statistic)
        self.batch_size = batch_size

    def fit(self, x, y=None):
        from sklearn.decomposition import IncrementalPCA

        a = matrix(x, minimum_rows=max(3, self.n_components))
        self.model = IncrementalPCA(
            n_components=self.n_components, batch_size=self.batch_size
        ).fit(a)
        self._refresh_scales(a)
        return self

    def _refresh_scales(self, a):
        q, t2 = self._statistics(a)
        self.qscale = max(float(q.mean()), self.scale_floor)
        self.tscale = max(float(t2.mean()), self.scale_floor)

    def partial_fit(self, x, y=None):
        a = matrix(x, minimum_rows=self.n_components)
        self.model.partial_fit(a)
        self._refresh_scales(a)
        return self


class SGDOneClassDetector(Detector):
    def __init__(self, **parameters):
        self.parameters = {"random_state": 0, **parameters}

    def fit(self, x, y=None):
        from sklearn.linear_model import SGDOneClassSVM

        self.model = SGDOneClassSVM(**self.parameters).fit(matrix(x, minimum_rows=3))
        return self

    def partial_fit(self, x, y=None):
        self.model.partial_fit(matrix(x))
        return self

    def score_samples(self, x):
        return -self.model.score_samples(matrix(x))
