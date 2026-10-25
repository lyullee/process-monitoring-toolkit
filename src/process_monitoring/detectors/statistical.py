"""Independent implementations of standard numerical monitoring operations."""

from __future__ import annotations
import numpy as np
from .base import Detector, matrix


class BoundsDetector(Detector):
    training = "none"

    def __init__(self, lower=None, upper=None, scale=1.0):
        if lower is None and upper is None:
            raise ValueError("at least one engineering bound is required")
        self.lower, self.upper, self.scale = lower, upper, scale

    def fit(self, x, y=None):
        a = matrix(x)
        self.lo = np.broadcast_to(
            -np.inf if self.lower is None else self.lower, (a.shape[1],)
        )
        self.hi = np.broadcast_to(
            np.inf if self.upper is None else self.upper, (a.shape[1],)
        )
        self.sc = np.broadcast_to(self.scale, (a.shape[1],))
        if (
            np.isnan(self.lo).any()
            or np.isnan(self.hi).any()
            or (self.lo >= self.hi).any()
            or not np.isfinite(self.sc).all()
            or (self.sc <= 0).any()
        ):
            raise ValueError("ordered bounds and finite positive scales required")
        return self

    def score_samples(self, x):
        a = matrix(x)
        return np.maximum((self.lo - a) / self.sc, (a - self.hi) / self.sc).max(axis=1)


class ZScoreDetector(Detector):
    def __init__(self, robust=True, aggregation="max", scale_floor=1e-6):
        if aggregation not in {"max", "mean", "l2"} or scale_floor <= 0:
            raise ValueError("invalid aggregation or scale floor")
        self.robust, self.aggregation, self.scale_floor = (
            robust,
            aggregation,
            scale_floor,
        )

    def fit(self, x, y=None):
        a = matrix(x, minimum_rows=2)
        self.center = np.median(a, axis=0) if self.robust else a.mean(axis=0)
        scale = (
            1.4826022185 * np.median(np.abs(a - self.center), axis=0)
            if self.robust
            else a.std(axis=0, ddof=1)
        )
        self.scale = np.maximum(scale, self.scale_floor)
        return self

    def contributions(self, x):
        return np.abs((matrix(x) - self.center) / self.scale)

    def score_samples(self, x):
        z = self.contributions(x)
        return (
            z.max(axis=1)
            if self.aggregation == "max"
            else z.mean(axis=1)
            if self.aggregation == "mean"
            else np.linalg.norm(z, axis=1)
        )


class AccumulationDetector(ZScoreDetector):
    """EWMA or two-sided CUSUM, reset at each independent scoring call."""

    reset_per_segment = True

    def __init__(self, kind="ewma", alpha=0.2, allowance=0.5, **kwargs):
        super().__init__(**kwargs)
        if kind not in {"ewma", "cusum"} or not 0 < alpha <= 1 or allowance < 0:
            raise ValueError("invalid sequential monitoring settings")
        self.kind, self.alpha, self.allowance = kind, alpha, allowance

    def score_samples(self, x):
        a = (matrix(x) - self.center) / self.scale
        state = np.zeros(a.shape[1])
        positive = state.copy()
        negative = state.copy()
        output = []
        for row in a:
            if self.kind == "ewma":
                state = self.alpha * row + (1 - self.alpha) * state
                output.append(float(np.abs(state).max()))
            else:
                positive = np.maximum(0, positive + row - self.allowance)
                negative = np.maximum(0, negative - row - self.allowance)
                output.append(float(np.maximum(positive, negative).max()))
        return np.asarray(output)


class SeasonalResidualDetector(Detector):
    """Seasonal position templates learned from the supplied normal sequence.

    Score positions start at phase zero unless the caller supplies a phase
    offset. No centered smoothing or future test sample enters the template.
    """

    reset_per_segment = True
    requires_contiguous_fit = True

    def __init__(self, period=24, phase_offset=0, scale_floor=1e-6):
        if period < 2:
            raise ValueError("period must be at least two")
        self.period, self.phase_offset, self.scale_floor = (
            period,
            phase_offset,
            scale_floor,
        )

    def fit(self, x, y=None):
        a = matrix(x, minimum_rows=2 * self.period)
        self.template = np.stack(
            [np.median(a[i :: self.period], axis=0) for i in range(self.period)]
        )
        residual = a - self.template[np.arange(len(a)) % self.period]
        self.scale = np.maximum(
            1.4826022185 * np.median(np.abs(residual), axis=0), self.scale_floor
        )
        return self

    def score_samples(self, x):
        a = matrix(x)
        phase = (np.arange(len(a)) + self.phase_offset) % self.period
        return np.abs((a - self.template[phase]) / self.scale).max(axis=1)


class GaussianDetector(Detector):
    def __init__(self, regularization=0.05):
        if not 0 < regularization <= 1:
            raise ValueError("regularization must be in (0, 1]")
        self.regularization = regularization

    def fit(self, x, y=None):
        from sklearn.covariance import ShrunkCovariance

        self.model = ShrunkCovariance(shrinkage=self.regularization).fit(
            matrix(x, minimum_rows=2)
        )
        return self

    def score_samples(self, x):
        return self.model.mahalanobis(matrix(x))


class DistributionTailDetector(Detector):
    def __init__(self, distribution="normal", tail="two_sided"):
        if distribution not in {"normal", "exponential"} or tail not in {
            "upper",
            "lower",
            "two_sided",
        }:
            raise ValueError("unknown distribution or tail")
        self.distribution, self.tail = distribution, tail

    def fit(self, x, y=None):
        from scipy.stats import norm, expon

        a = matrix(x, minimum_rows=3)
        self.model = norm if self.distribution == "normal" else expon
        self.parameters = [self.model.fit(column) for column in a.T]
        if any(p[-1] <= 0 for p in self.parameters):
            raise ValueError(
                "distribution scale is zero; use a deterministic engineering rule"
            )
        return self

    def score_samples(self, x):
        a = matrix(x)
        scores = []
        for column, parameters in zip(a.T, self.parameters):
            lower = self.model.cdf(column, *parameters)
            upper = self.model.sf(column, *parameters)
            p = (
                upper
                if self.tail == "upper"
                else lower
                if self.tail == "lower"
                else np.minimum(1, 2 * np.minimum(lower, upper))
            )
            scores.append(-np.log(np.maximum(p, np.finfo(float).tiny)))
        return np.stack(scores, axis=1).max(axis=1)


class FuzzyRuleDetector(Detector):
    """Weighted trapezoidal memberships for explicitly declared abnormal ranges."""

    training = "none"

    def __init__(self, rules, aggregation="max"):
        if not rules or aggregation not in {"max", "mean"}:
            raise ValueError("rules and a supported aggregation required")
        self.rules, self.aggregation = rules, aggregation

    def fit(self, x, y=None):
        a = matrix(x)
        for rule in self.rules:
            points = np.asarray(rule["points"], float)
            if (
                points.shape != (4,)
                or not np.isfinite(points).all()
                or (np.diff(points) < 0).any()
                or points[0] == points[-1]
            ):
                raise ValueError("four finite ordered trapezoid points required")
            if (
                not 0 <= rule["column"] < a.shape[1]
                or not 0 < rule.get("weight", 1) <= 1
            ):
                raise ValueError("invalid rule column or weight")
        return self

    def score_samples(self, x):
        a = matrix(x)
        memberships = []
        for rule in self.rules:
            lo, left, right, hi = rule["points"]
            v = a[:, rule["column"]]
            rise = np.where(v >= left, 1, (v - lo) / max(left - lo, 1e-12))
            fall = np.where(v <= right, 1, (hi - v) / max(hi - right, 1e-12))
            memberships.append(
                np.minimum(rise, fall).clip(0, 1) * rule.get("weight", 1)
            )
        return getattr(np, self.aggregation)(np.stack(memberships), axis=0)
