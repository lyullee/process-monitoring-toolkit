import numpy as np
import pytest
from process_monitoring import SignalBatch, create_detector
from process_monitoring.config import monitor_from_config
from process_monitoring.detectors.ensemble import ScoreEnsemble
from process_monitoring.preprocessing import FeatureSelector


def test_json_configuration_produces_a_working_parameterized_monitor():
    config = {
        "schema": "process-monitoring.monitor.v1",
        "detector": "bounds",
        "parameters": {"upper": 3},
        "threshold": 0,
        "normalize": False,
    }
    b = SignalBatch(np.arange(3), np.array([[0.0], [2.0], [5.0]]), ("x",))
    model = monitor_from_config(config).fit(b)
    assert model.score(b).alarms.tolist() == [False, False, True]
    with pytest.raises(ValueError):
        monitor_from_config({**config, "misspelled": 5})


def test_feature_selection_fits_training_labels_and_uses_fixed_support():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(100, 4))
    y = (x[:, 0] > 0).astype(int)
    for method in ["anova", "mutual_information"]:
        selector = FeatureSelector(method=method, k=1).fit(x, y)
        assert selector.selected_indices().tolist() == [0]
        assert selector.transform(x[:5]).shape == (5, 1)
    with pytest.raises(ValueError):
        FeatureSelector(method="anova").fit(x)


def test_score_ensemble_preserves_query_independence():
    rng = np.random.default_rng(4)
    train = rng.normal(size=(50, 3))
    query = rng.normal(size=(10, 3))
    d = ScoreEnsemble([create_detector("zscore"), create_detector("pca")]).fit(train)
    np.testing.assert_allclose(d.score_samples(query)[:3], d.score_samples(query[:3]))
