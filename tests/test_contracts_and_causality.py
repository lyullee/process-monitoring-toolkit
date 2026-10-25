import numpy as np
import pytest
from process_monitoring import SignalBatch, Monitor, create_detector
from process_monitoring.features import WindowFeatures, sequence_windows
from process_monitoring.pipeline import ModeMonitor
from process_monitoring.events import AlarmPolicy
from process_monitoring.evaluation import evaluate, episode_split


def batch(x, **kwargs):
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    return SignalBatch(
        np.arange(len(x), dtype=float),
        x,
        tuple(f"x{i}" for i in range(x.shape[1])),
        **kwargs,
    )


def test_contract_rejects_clock_reordering_and_duplicate_channels():
    with pytest.raises(ValueError):
        SignalBatch([0, 0], [[1], [2]], ("x",))
    with pytest.raises(ValueError):
        SignalBatch([0, 1], [[1, 2], [2, 3]], ("x", "x"))
    with pytest.raises(ValueError):
        SignalBatch([0, 1], [[1, 2], [3, 4]], ("x", "y"), valid=np.ones((2, 1), bool))


def test_refitting_invalidates_earlier_calibration():
    model = (
        Monitor(create_detector("zscore"))
        .fit(batch(np.arange(20)))
        .calibrate(batch(np.arange(10)))
    )
    model.fit(batch(np.arange(20) + 100))
    with pytest.raises(ValueError):
        model.score(batch(np.arange(10)))


def test_input_is_copied_and_invalid_cannot_become_normal():
    x = np.array([[1.0], [2.0], [3.0]])
    b = batch(x)
    x[0] = 999
    assert b.values[0, 0] == 1
    model = Monitor(create_detector("bounds", upper=5)).fit(b)
    result = model.score(batch([1, np.nan, 10]))
    assert result.valid.tolist() == [True, False, True]
    assert result.alarms.tolist() == [False, False, True]
    assert result.to_dict()["scores"][1] is None


def test_features_and_forecasts_are_prefix_causal():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(100, 2))
    feature = WindowFeatures(8, ("mean", "std", "slope"))
    a, _ = feature.transform(batch(x))
    b, _ = feature.transform(batch(x[:50]))
    np.testing.assert_allclose(a[:50], b, equal_nan=True)
    model = Monitor(create_detector("lag_ridge", window=8), threshold=3).fit(
        batch(x[:40])
    )
    full = model.score(batch(x[40:]))
    prefix = model.score(batch(x[40:70]))
    np.testing.assert_allclose(full.scores[:30], prefix.scores, equal_nan=True)


def test_no_window_crosses_an_episode_or_declared_gap():
    b = batch(np.ones((8, 1)), episodes=np.array([0, 0, 0, 0, 1, 1, 1, 1]))
    _, ok = WindowFeatures(3).transform(b)
    assert ok.tolist() == [False, False, True, True, False, False, True, True]
    _, index = sequence_windows(b, 3)
    assert index.tolist() == [2, 3, 6, 7]
    b = SignalBatch([0, 1, 2, 10], np.ones((4, 1)), ("x",))
    _, ok = WindowFeatures(2, max_gap_s=2).transform(b)
    assert not ok[-1]


def test_calibration_is_required_and_does_not_refit_model():
    model = Monitor(create_detector("zscore")).fit(batch(np.arange(20)))
    center = model.detector.center.copy()
    with pytest.raises(ValueError):
        model.score(batch(np.arange(10)))
    model.calibrate(batch(np.arange(10)), false_alarm_fraction=0.1)
    np.testing.assert_array_equal(center, model.detector.center)


def test_mode_monitor_abstains_for_unseen_modes():
    b = batch(np.arange(20), modes=np.array(["A"] * 20))
    m = ModeMonitor(lambda: Monitor(create_detector("bounds", upper=30))).fit(b)
    result = m.score(batch([2, 3], modes=np.array(["A", "B"])))
    assert result.valid.tolist() == [True, False]


def test_persistence_requires_observed_elapsed_time_and_resets_on_unknown():
    policy = AlarmPolicy(trigger=2, reset=1, persistence_s=2, max_gap_s=2)
    assert policy.update(0, 3)["state"] == "PENDING"
    assert policy.update(1, 3, valid=False)["state"] == "UNKNOWN"
    assert not policy.update(2, 3)["active"]
    assert policy.update(4, 3)["active"]
    assert not policy.update(5, 0)["active"]


def test_evaluation_never_expands_one_alarm_to_an_entire_event():
    model = Monitor(create_detector("bounds", upper=1)).fit(batch([0, 0, 0]))
    result = model.score(batch([0, 0, 0, 2, 0, 0]))
    report = evaluate(result, [0, 0, 1, 1, 1, 1])
    assert report["recall"] == 0.25 and report["event_recall"] == 1
    assert report["detection_delay_s_median"] == 1
    assert not report["point_adjustment"]


def test_episode_partition_rejects_overlap():
    b = batch(np.arange(8), episodes=np.arange(8))
    with pytest.raises(ValueError):
        episode_split(b, [0, 1], [1, 2], [3, 4])


def test_serialization_preserves_scores(tmp_path):
    model = Monitor(create_detector("pca"), threshold=4).fit(
        batch(np.random.default_rng(2).normal(size=(30, 3)))
    )
    path = tmp_path / "model.pkl"
    model.save(path)
    loaded = Monitor.load(path)
    b = batch(np.ones((4, 3)))
    np.testing.assert_allclose(model.score(b).scores, loaded.score(b).scores)
