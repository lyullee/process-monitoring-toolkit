import numpy as np
import pytest
from process_monitoring import Monitor, SignalBatch, StreamingMonitor, create_detector
from process_monitoring.features import WindowFeatures, sequence_windows


def test_windows_abstain_at_observed_mode_changes():
    b = SignalBatch(
        np.arange(8), np.ones((8, 1)), ("PT",), modes=np.repeat(["idle", "run"], 4)
    )
    _, valid = WindowFeatures(window=3).transform(b)
    assert valid.tolist() == [False, False, True, True, False, False, True, True]
    _, ends = sequence_windows(b, 3)
    assert ends.tolist() == [2, 3, 6, 7]


def test_batch_state_resets_match_stream_at_mode_changes():
    rng = np.random.default_rng(17)
    train = SignalBatch(np.arange(40), rng.normal(size=(40, 1)), ("PT",))
    b = SignalBatch(
        np.arange(12), np.ones((12, 1)), ("PT",), modes=np.repeat(["idle", "run"], 6)
    )
    model = Monitor(create_detector("ewma"), threshold=3).fit(train)
    stream = StreamingMonitor(model)
    actual = [
        stream.update(t, row, mode=mode)["score"]
        for t, row, mode in zip(b.time_s, b.values, b.modes)
    ]
    np.testing.assert_allclose(actual, model.score(b).scores)


def test_phase_training_rejects_a_mode_switch():
    b = SignalBatch(
        np.arange(20), np.ones((20, 1)), ("PT",), modes=np.repeat([0, 1], 10)
    )
    with pytest.raises(ValueError, match="training mode"):
        Monitor(create_detector("seasonal", period=4), threshold=3).fit(b)


def test_stream_quality_mask_cannot_broadcast():
    b = SignalBatch(np.arange(10), np.ones((10, 2)), ("PT", "TT"))
    stream = StreamingMonitor(
        Monitor(create_detector("bounds", upper=5), threshold=0).fit(b)
    )
    with pytest.raises(ValueError, match="mask mismatch"):
        stream.update(0, [1, 1], valid=[True])
