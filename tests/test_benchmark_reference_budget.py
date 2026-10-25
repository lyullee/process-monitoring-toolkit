import runpy
from pathlib import Path
import numpy as np
from process_monitoring import Monitor, SignalBatch
from process_monitoring.detectors.base import Detector
from process_monitoring.features import WindowFeatures


def test_reference_budget_preserves_causal_windows_and_full_training_scaler():
    definitions = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/benchmark.py")
    )

    class Spy(Detector):
        def fit(self, x, y=None):
            self.reference = x.copy()
            return self

        def score_samples(self, x):
            return np.zeros(len(x))

    inner = Spy()
    wrapper = definitions["ReferenceBudget"](inner, maximum_rows=12)
    batch = SignalBatch(np.arange(100) * 600, np.arange(100).reshape(-1, 1), ("PT",))
    features = WindowFeatures(window=4, statistics=("mean",), max_gap_s=1800)
    model = Monitor(wrapper, features, threshold=1).fit(batch)
    expected, valid = features.transform(batch)
    assert valid.sum() == 97 and inner.reference.shape == (12, 1)
    np.testing.assert_allclose(model.scaler.mean_, expected[valid].mean(axis=0))
    transformed = model.scaler.transform(expected[valid])
    np.testing.assert_allclose(inner.reference, transformed[wrapper.selected_indices])
    assert model.score(batch).valid.sum() == 97
