"""Optional image features and strictly aligned cross-sensor feature fusion."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .contracts import SignalBatch


@dataclass
class ImageFeatures:
    histogram_bins: int = 16
    lbp_points: int = 8
    lbp_radius: float = 1.0
    gabor_frequencies: tuple = (0.1, 0.25)

    def transform(self, images):
        """Accept RGB floats in [0,1], yielding HSV, texture and Gabor features."""
        try:
            from skimage.color import rgb2hsv, rgb2gray
            from skimage.feature import local_binary_pattern
            from skimage.filters import gabor
        except ImportError as e:
            raise ImportError("Install process-monitoring-toolkit[image]") from e
        if self.histogram_bins < 2 or self.lbp_points < 1 or self.lbp_radius <= 0:
            raise ValueError("invalid image feature settings")
        output = []
        for image in images:
            image = np.asarray(image, float)
            if (
                image.ndim != 3
                or image.shape[-1] != 3
                or not np.isfinite(image).all()
                or image.min() < 0
                or image.max() > 1
            ):
                raise ValueError("finite RGB images in [0,1] required")
            hsv = rgb2hsv(image)
            gray = rgb2gray(image)
            features = []
            for channel in np.moveaxis(hsv, -1, 0):
                hist = np.histogram(channel, bins=self.histogram_bins, range=(0, 1))[
                    0
                ].astype(float)
                features.extend(hist / max(hist.sum(), 1))
            texture = local_binary_pattern(
                np.rint(gray * 255).astype(np.uint8),
                self.lbp_points,
                self.lbp_radius,
                method="uniform",
            )
            hist = np.histogram(texture, bins=np.arange(self.lbp_points + 3))[0].astype(
                float
            )
            features.extend(hist / max(hist.sum(), 1))
            for frequency in self.gabor_frequencies:
                if not 0 < frequency < 0.5:
                    raise ValueError("Gabor frequency must lie in (0, 0.5)")
                real, imag = gabor(gray, frequency=frequency)
                magnitude = np.hypot(real, imag)
                features.extend([float(magnitude.mean()), float(magnitude.std())])
            output.append(features)
        return np.asarray(output)


def fuse_aligned(*batches):
    """Fuse prealigned features without inventing temporal correspondences."""
    if not batches:
        raise ValueError("at least one batch required")
    first = batches[0]
    for batch in batches[1:]:
        if not np.array_equal(batch.time_s, first.time_s) or not np.array_equal(
            batch.episodes, first.episodes
        ):
            raise ValueError(
                "fusion requires identical explicit clocks and episode boundaries"
            )
        if (batch.modes is None) != (first.modes is None) or (
            batch.modes is not None and not np.array_equal(batch.modes, first.modes)
        ):
            raise ValueError("fusion mode mismatch")
    channels = sum((b.channels for b in batches), ())
    if len(set(channels)) != len(channels):
        raise ValueError("rename colliding feature channels explicitly")
    units = sum((b.units or tuple("1" for _ in b.channels) for b in batches), ())
    return SignalBatch(
        first.time_s,
        np.concatenate([b.values for b in batches], axis=1),
        channels,
        units,
        np.concatenate([b.valid for b in batches], axis=1),
        first.episodes,
        first.modes,
        "fused",
        {"input_origins": [b.origin for b in batches], "alignment": "exact"},
    )
