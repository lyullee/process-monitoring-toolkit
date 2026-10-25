"""Fit, calibrate and score are distinct, reproducible pipeline operations."""

from __future__ import annotations
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from .contracts import SignalBatch, DetectionResult
from .features import WindowFeatures


class Monitor:
    def __init__(self, detector, features=None, *, normalize=None, threshold=None):
        self.detector = detector
        self.features = features or WindowFeatures()
        self.normalize = (
            detector.training != "none" if normalize is None else bool(normalize)
        )
        self.threshold = (
            0.0 if threshold is None and detector.training == "none" else threshold
        )
        self._configured_threshold = self.threshold
        self.fitted = False
        self.scaler = None

    def fit(self, batch: SignalBatch, labels=None):
        continuing = self.fitted and getattr(self.detector, "warm_start", False)
        if continuing and (
            batch.channels != self.channels or batch.units != self.units
        ):
            raise ValueError(
                "warm-start transfer requires the same ordered channel/unit contract"
            )
        self.fitted = False
        if not continuing:
            self.scaler = None
        self.threshold = self._configured_threshold
        if hasattr(self, "calibration"):
            del self.calibration
        if labels is not None and np.asarray(labels).shape != (len(batch.time_s),):
            raise ValueError("labels must align with the original sample rows")
        self.channels, self.units = batch.channels, batch.units
        if self.detector.sequence:
            self.detector.fit_batch(batch, labels)
        else:
            x, ok = self.features.transform(batch)
            if not ok.any():
                raise ValueError("no usable training windows")
            if self.detector.requires_contiguous_fit:
                indices = np.flatnonzero(ok)
                if (np.diff(indices) != 1).any() or np.unique(
                    batch.episodes[indices]
                ).size != 1:
                    raise ValueError(
                        "this detector requires one contiguous training episode"
                    )
                if batch.modes is not None and np.any(
                    batch.modes[indices] != batch.modes[indices[0]]
                ):
                    raise ValueError(
                        "this detector requires one uninterrupted training mode"
                    )
                if (
                    self.features.max_gap_s is not None
                    and (np.diff(batch.time_s[indices]) > self.features.max_gap_s).any()
                ):
                    raise ValueError("training clock contains an excessive gap")
            a = x[ok]
            if self.normalize:
                if self.scaler is None:
                    self.scaler = StandardScaler().fit(a)
                a = self.scaler.transform(a)
            self.detector.fit(a, None if labels is None else np.asarray(labels)[ok])
        self.fitted = True
        return self

    def partial_fit(self, batch, labels=None, *, normal_confirmed=False):
        if not self.fitted or not hasattr(self.detector, "partial_fit"):
            raise ValueError(
                "detector does not support incremental updates after initial fitting"
            )
        if normal_confirmed is not True:
            raise ValueError(
                "normal-reference updates require an explicit external normal-data confirmation"
            )
        if labels is not None and (
            np.asarray(labels).shape != (len(batch.time_s),)
            or np.any(np.asarray(labels) != 0)
        ):
            raise ValueError(
                "incremental normal-reference labels must be aligned and all normal"
            )
        if batch.channels != self.channels or batch.units != self.units:
            raise ValueError("incremental update channel/unit mismatch")
        x, ok = self.features.transform(batch)
        if not ok.any():
            raise ValueError("no usable update windows")
        a = x[ok]
        if self.scaler is not None:
            a = self.scaler.transform(a)
        self.detector.partial_fit(a, None if labels is None else np.asarray(labels)[ok])
        self.threshold = None
        if hasattr(self, "calibration"):
            del self.calibration
        return self

    def _scores(self, batch):
        if not self.fitted:
            raise ValueError("fit the monitor before scoring")
        if batch.channels != self.channels or batch.units != self.units:
            raise ValueError(
                "channel order or units changed; supply a declared adapter"
            )
        if self.detector.sequence:
            score = self.detector.score_batch(batch)
            return score, np.isfinite(score)
        x, ok = self.features.transform(batch)
        score = np.full(len(x), np.nan)
        # Missing samples, experiment changes and declared clock gaps reset a
        # sequence statistic rather than compressing the time axis silently.
        indices = np.flatnonzero(ok)
        if len(indices):
            split = np.diff(indices) != 1
            split |= batch.episodes[indices[1:]] != batch.episodes[indices[:-1]]
            if batch.modes is not None:
                split |= batch.modes[indices[1:]] != batch.modes[indices[:-1]]
            if self.features.max_gap_s is not None:
                split |= np.diff(batch.time_s[indices]) > self.features.max_gap_s
            groups = (
                np.split(indices, np.flatnonzero(split) + 1)
                if self.detector.reset_per_segment
                else [indices]
            )
            for group in groups:
                a = x[group]
                if self.scaler is not None:
                    a = self.scaler.transform(a)
                result = np.asarray(self.detector.score_samples(a), dtype=float)
                if result.shape != (len(group),):
                    raise ValueError("detector returned misaligned scores")
                score[group] = result
        return score, ok & np.isfinite(score)

    def calibrate(self, normal_batch, *, false_alarm_fraction=0.01):
        if not 0 < false_alarm_fraction < 1:
            raise ValueError("false_alarm_fraction must lie in (0, 1)")
        scores, valid = self._scores(normal_batch)
        if valid.sum() < 2:
            raise ValueError("at least two usable calibration scores are required")
        self.threshold = float(
            np.quantile(scores[valid], 1 - false_alarm_fraction, method="higher")
        )
        self.calibration = {
            "rows": int(valid.sum()),
            "false_alarm_fraction": false_alarm_fraction,
            "interpretation": "empirical calibration quantile, not a guaranteed future false alarm rate",
        }
        return self

    def score(self, batch):
        if self.threshold is None or not np.isfinite(self.threshold):
            raise ValueError(
                "a finite engineering or separately calibrated threshold is required"
            )
        scores, valid = self._scores(batch)
        alarms = valid & (scores > self.threshold)
        return DetectionResult(
            batch.time_s.copy(),
            scores,
            alarms,
            valid,
            float(self.threshold),
            type(self.detector).__name__,
            {
                "origin": batch.origin,
                "channels": list(batch.channels),
                "calibration": getattr(self, "calibration", None),
                "physical_control_actions": False,
            },
        )

    def save(self, path, *, write_recipe=True):
        import cloudpickle
        import hashlib, json

        if not self.fitted:
            raise ValueError("cannot save an unfitted monitor")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            cloudpickle.dump(self, stream)
        if write_recipe:
            from .provenance import monitor_recipe

            recipe = monitor_recipe(self)
            recipe["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            path.with_suffix(path.suffix + ".recipe.json").write_text(
                json.dumps(recipe, indent=2, allow_nan=False), encoding="utf-8"
            )

    @classmethod
    def load(cls, path, *, verify_recipe=True):
        """Load a trusted local model artifact; pickle files can execute Python."""
        import cloudpickle
        import hashlib, json

        path = Path(path)
        sidecar = path.with_suffix(path.suffix + ".recipe.json")
        if verify_recipe and sidecar.exists():
            recipe = json.loads(sidecar.read_text(encoding="utf-8"))
            if (
                recipe.get("model_sha256")
                != hashlib.sha256(path.read_bytes()).hexdigest()
            ):
                raise ValueError("model artifact does not match its recipe hash")
        with path.open("rb") as stream:
            value = cloudpickle.load(stream)
        if not isinstance(value, cls):
            raise ValueError("artifact is not a Monitor")
        return value


class ModeMonitor:
    """Independent monitors by observed operating mode; unseen modes abstain."""

    def __init__(self, factory):
        self.factory, self.monitors = factory, {}

    def fit(self, batch, labels=None):
        if batch.modes is None:
            raise ValueError("explicit observed modes are required")
        self.monitors = {}
        for mode in np.unique(batch.modes):
            indices = np.flatnonzero(batch.modes == mode)
            self.monitors[str(mode)] = self.factory().fit(
                _mode_subset(batch, indices),
                None if labels is None else np.asarray(labels)[indices],
            )
        return self

    def calibrate(self, batch, **parameters):
        if batch.modes is None:
            raise ValueError("explicit observed modes required")
        for mode, model in self.monitors.items():
            indices = np.flatnonzero(batch.modes.astype(str) == mode)
            if len(indices):
                model.calibrate(_mode_subset(batch, indices), **parameters)
        return self

    def score(self, batch):
        if batch.modes is None:
            raise ValueError("explicit observed modes required")
        scores = np.full(len(batch.time_s), np.nan)
        alarms = np.zeros(len(scores), bool)
        valid = alarms.copy()
        for mode, model in self.monitors.items():
            indices = np.flatnonzero(batch.modes.astype(str) == mode)
            if not len(indices):
                continue
            result = model.score(_mode_subset(batch, indices))
            # Mode scores are margins in units of that monitor's threshold.
            scores[indices] = result.scores - result.threshold
            alarms[indices], valid[indices] = result.alarms, result.valid
        return DetectionResult(
            batch.time_s,
            scores,
            alarms,
            valid,
            0.0,
            "ModeMonitor",
            {"unseen_mode": "abstain"},
        )


def _mode_subset(batch, indices):
    sub = batch.subset(indices)
    boundaries = np.r_[
        True, (np.diff(indices) != 1) | (sub.episodes[1:] != sub.episodes[:-1])
    ]
    return SignalBatch(
        sub.time_s,
        sub.values,
        sub.channels,
        sub.units,
        sub.valid,
        np.cumsum(boundaries),
        sub.modes,
        sub.origin,
        sub.metadata,
    )
