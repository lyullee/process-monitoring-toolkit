"""Explicit train-only preprocessing and optional offline exploratory transforms."""

from __future__ import annotations
import numpy as np
from scipy.signal import stft


class TrainingMedianImputer:
    """Explicit opt-in for tabular missing data; sensor validity is not inferred."""

    def fit(self, x):
        a = np.asarray(x, float)
        if a.ndim != 2 or np.isinf(a).any():
            raise ValueError("matrix with finite values or NaN required")
        self.keep = np.any(np.isfinite(a), axis=0)
        if not self.keep.any():
            raise ValueError("no observed training columns")
        self.medians = np.nanmedian(a[:, self.keep], axis=0)
        return self

    def transform(self, x):
        a = np.asarray(x, float)[:, self.keep].copy()
        if np.isinf(a).any():
            raise ValueError("infinite measurements cannot be imputed")
        return np.where(np.isnan(a), self.medians, a)


class FeatureSelector:
    def __init__(self, method="variance", k=10, threshold=0.0, seed=0):
        if method not in {"variance", "mutual_information", "anova"}:
            raise ValueError("unknown feature selector")
        self.method, self.k, self.threshold, self.seed = method, k, threshold, seed

    def fit(self, x, y=None):
        from sklearn.feature_selection import (
            VarianceThreshold,
            SelectKBest,
            mutual_info_classif,
            f_classif,
        )
        from functools import partial

        if self.method == "variance":
            self.model = VarianceThreshold(self.threshold).fit(x)
        else:
            if y is None:
                raise ValueError(
                    "label-based feature selection requires training labels"
                )
            score = (
                partial(mutual_info_classif, random_state=self.seed)
                if self.method == "mutual_information"
                else f_classif
            )
            self.model = SelectKBest(score_func=score, k=self.k).fit(x, y)
        return self

    def transform(self, x):
        return self.model.transform(x)

    def selected_indices(self):
        return self.model.get_support(indices=True)


def spectral_features(window, sampling_rate_hz):
    """Features of an already completed window, one row per input channel."""
    from scipy.signal import periodogram

    a = np.asarray(window, float)
    if a.ndim == 1:
        a = a[:, None]
    if len(a) < 3 or sampling_rate_hz <= 0 or not np.isfinite(a).all():
        raise ValueError("finite completed window and positive sampling rate required")
    frequency, power = periodogram(a, fs=sampling_rate_hz, axis=0)
    total = power.sum(axis=0)
    p = power / np.maximum(total, 1e-12)
    return {
        "dominant_frequency_hz": frequency[power.argmax(axis=0)],
        "spectral_centroid_hz": (frequency[:, None] * p).sum(axis=0),
        "spectral_entropy": -(p * np.log(np.maximum(p, 1e-12))).sum(axis=0),
        "spectral_energy": total,
    }


def time_frequency(window, sampling_rate_hz, segment_samples=64):
    """STFT of a completed buffer; outputs include time-bin positions."""
    if sampling_rate_hz <= 0 or segment_samples < 2:
        raise ValueError("invalid STFT settings")
    a = np.asarray(window, float)
    if not np.isfinite(a).all():
        raise ValueError("finite completed buffer required")
    return stft(
        a,
        fs=sampling_rate_hz,
        nperseg=min(segment_samples, len(a)),
        boundary=None,
        padded=False,
        axis=0,
    )


def offline_stl(values, period, *, robust=True):
    """Exploratory decomposition uses neighboring/future values; never a live detector."""
    from statsmodels.tsa.seasonal import STL

    a = np.asarray(values, float)
    if a.ndim != 1 or not np.isfinite(a).all():
        raise ValueError("finite univariate sequence required")
    result = STL(a, period=period, robust=robust).fit()
    return {
        "trend": result.trend,
        "seasonal": result.seasonal,
        "residual": result.resid,
        "causal": False,
    }
