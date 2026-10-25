"""Every score increases with abnormality; calibration is a separate operation."""

from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


def matrix(x, *, minimum_rows=1):
    a = np.asarray(x, dtype=float)
    if (
        a.ndim != 2
        or len(a) < minimum_rows
        or a.shape[1] == 0
        or not np.isfinite(a).all()
    ):
        raise ValueError(
            "a finite, nonempty two-dimensional feature matrix is required"
        )
    return a


class Detector(ABC):
    training = "normal"
    sequence = False
    reset_per_segment = False
    requires_contiguous_fit = False

    @abstractmethod
    def fit(self, x, y=None): ...

    @abstractmethod
    def score_samples(self, x): ...

    def get_config(self):
        return {
            "class": type(self).__name__,
            "training": self.training,
            "registry_name": getattr(self, "registry_name", None),
            "parameters": getattr(self, "registry_parameters", {}),
        }
