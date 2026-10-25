"""Causal prediction and subsequence novelty baselines."""

from __future__ import annotations
import numpy as np
from .base import Detector
from ..features import sequence_windows


class LagRegressionDetector(Detector):
    sequence = True

    def __init__(self, window=12, kind="ridge", alpha=1.0, max_gap_s=None):
        if window < 2 or kind not in {"ridge", "ard", "bayesian_ridge"}:
            raise ValueError("invalid lag regression settings")
        self.window, self.kind, self.alpha, self.max_gap_s = (
            window,
            kind,
            alpha,
            max_gap_s,
        )

    def fit(self, x, y=None):
        raise ValueError("use Monitor.fit or fit_batch")

    def score_samples(self, x):
        raise ValueError("use Monitor.score or score_batch")

    def _windows(self, batch):
        x, index = sequence_windows(batch, self.window, max_gap_s=self.max_gap_s)
        if not len(index):
            return None, None, index
        z = (x - self.center) / self.scale
        return z[:, :-1].reshape(len(z), -1), z[:, -1], index

    def fit_batch(self, batch, labels=None):
        from sklearn.linear_model import Ridge, ARDRegression, BayesianRidge
        from sklearn.multioutput import MultiOutputRegressor

        a = batch.values[batch.valid.all(axis=1)]
        self.center = a.mean(axis=0)
        self.scale = np.maximum(a.std(axis=0), 1e-6)
        x, y, index = self._windows(batch)
        if len(index) < 3:
            raise ValueError("not enough complete training windows")
        self.model = (
            Ridge(alpha=self.alpha)
            if self.kind == "ridge"
            else MultiOutputRegressor(
                ARDRegression() if self.kind == "ard" else BayesianRidge()
            )
        )
        self.model.fit(x, y)
        self.error_scale = np.maximum(np.std(y - self.model.predict(x), axis=0), 1e-3)
        return self

    def score_batch(self, batch):
        x, y, index = self._windows(batch)
        score = np.full(len(batch.time_s), np.nan)
        if len(index):
            score[index] = np.abs((y - self.model.predict(x)) / self.error_scale).max(
                axis=1
            )
        return score


class ARIMADetector(Detector):
    """Frozen parameters, causal Kalman updates; each scoring call starts anew."""

    reset_per_segment = True
    requires_contiguous_fit = True

    def __init__(self, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), maxiter=100):
        self.order, self.seasonal_order, self.maxiter = order, seasonal_order, maxiter

    def fit(self, x, y=None):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        from .base import matrix

        a = matrix(x, minimum_rows=10)
        self.models = []
        for column in a.T:
            model = SARIMAX(
                column,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=True,
                enforce_invertibility=True,
            ).fit(disp=False, maxiter=self.maxiter)
            self.models.append(model)
        return self

    def score_samples(self, x):
        from .base import matrix

        a = matrix(x)
        errors = []
        for i, model in enumerate(self.models):
            extended = model.extend(a[:, i])
            errors.append(
                np.abs(extended.filter_results.standardized_forecasts_error[0])
            )
        return np.stack(errors, axis=1).max(axis=1)


class MatrixProfileDetector(Detector):
    sequence = True

    def __init__(self, window=24, max_reference_samples=5000, max_gap_s=None):
        if window < 3 or max_reference_samples < 1:
            raise ValueError("invalid subsequence settings")
        self.window, self.max_reference_samples, self.max_gap_s = (
            window,
            max_reference_samples,
            max_gap_s,
        )

    def fit(self, x, y=None):
        raise ValueError("use Monitor.fit or fit_batch")

    def score_samples(self, x):
        raise ValueError("use Monitor.score or score_batch")

    def fit_batch(self, batch, labels=None):
        if batch.values.shape[1] != 1:
            raise ValueError("STUMPY reference adapter requires one declared channel")
        _, index = sequence_windows(batch, self.window, max_gap_s=self.max_gap_s)
        if not len(index):
            raise ValueError("no complete reference subsequences")
        # Store each eligible reference separately; no artificial boundary
        # creates a training subsequence across two independent episodes.
        starts = index + 1 - self.window
        if len(starts) > self.max_reference_samples:
            starts = starts[
                np.linspace(0, len(starts) - 1, self.max_reference_samples, dtype=int)
            ]
        self.reference = [
            batch.values[start : start + self.window, 0].copy() for start in starts
        ]
        return self

    def score_batch(self, batch):
        try:
            import stumpy
        except ImportError as e:
            raise ImportError(
                "Install process-monitoring-toolkit[matrix-profile]"
            ) from e
        if batch.values.shape[1] != 1:
            raise ValueError("one channel required")
        windows, index = sequence_windows(batch, self.window, max_gap_s=self.max_gap_s)
        out = np.full(len(batch.time_s), np.nan)
        for sequence, end in zip(windows, index):
            out[end] = min(
                float(stumpy.mass(sequence[:, 0], reference)[0])
                for reference in self.reference
            )
        return out
