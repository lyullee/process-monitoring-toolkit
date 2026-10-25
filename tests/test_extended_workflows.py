import numpy as np
import pytest
from process_monitoring import SignalBatch, Monitor, create_detector
from process_monitoring.streaming import StreamingMonitor
from process_monitoring.preprocessing import (
    TrainingMedianImputer,
    spectral_features,
    offline_stl,
)
from process_monitoring.multimodal import ImageFeatures, fuse_aligned
from process_monitoring.quality import QualityPolicy


def signal(x):
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    return SignalBatch(
        np.arange(len(x), dtype=float), x, tuple(f"x{i}" for i in range(x.shape[1]))
    )


@pytest.mark.parametrize(
    "name", ["zscore", "ewma", "cusum", "seasonal", "lag_ridge", "lstm"]
)
def test_streaming_matches_causal_batch_for_a_complete_episode(name):
    rng = np.random.default_rng(8)
    train = signal(rng.normal(size=(100, 2)))
    test = signal(rng.normal(size=(30, 2)))
    settings = {}
    if name == "lag_ridge":
        settings = {"window": 5}
    if name == "lstm":
        torch = pytest.importorskip("torch")
        torch.set_num_threads(1)
        settings = {"window": 5, "epochs": 1, "hidden": 4}
    model = Monitor(create_detector(name, **settings), threshold=2).fit(train)
    stream = StreamingMonitor(model)
    outputs = [stream.update(t, row) for t, row in zip(test.time_s, test.values)]
    actual = np.array([np.nan if r["score"] is None else r["score"] for r in outputs])
    np.testing.assert_allclose(
        actual, model.score(test).scores, equal_nan=True, atol=1e-5
    )


def test_streaming_invalid_sample_and_episode_reset_warmup():
    model = Monitor(create_detector("lag_ridge", window=4), threshold=2).fit(
        signal(np.random.default_rng(3).normal(size=(40, 1)))
    )
    stream = StreamingMonitor(model)
    for t in range(4):
        out = stream.update(t, [1])
    assert out["valid"]
    assert not stream.update(4, [np.nan])["valid"]
    assert not stream.update(5, [1])["valid"]
    assert not stream.update(6, [1], episode=1)["valid"]


@pytest.mark.parametrize(
    "name", ["distribution_tail", "genetic_kmeans", "genetic_fuzzy_cmeans"]
)
def test_extended_normal_models(name):
    x = np.random.default_rng(4).normal(size=(60, 3))
    d = create_detector(name).fit(x)
    assert np.isfinite(d.score_samples(x[:4])).all()


def test_fuzzy_memberships_are_bounded_and_configurable():
    d = create_detector(
        "fuzzy_rules", rules=[{"column": 0, "points": [0, 1, 2, 3]}]
    ).fit(np.ones((3, 1)))
    np.testing.assert_allclose(
        d.score_samples(np.array([[-1], [0.5], [1.5], [2.5], [4]])), [0, 0.5, 1, 0.5, 0]
    )


def test_imputer_uses_training_values_only():
    d = TrainingMedianImputer().fit([[1, np.nan], [3, np.nan]])
    out = d.transform([[np.nan, 10000], [99, np.nan]])
    assert out.shape == (2, 1) and out[0, 0] == 2


def test_spectral_features_identify_known_frequency():
    t = np.arange(1000) / 100
    x = np.sin(2 * np.pi * 7 * t)
    assert spectral_features(x, 100)["dominant_frequency_hz"][0] == pytest.approx(7)


def test_stl_is_explicitly_noncausal_and_not_a_live_detector():
    pytest.importorskip("statsmodels")
    result = offline_stl(np.sin(np.arange(100) * 2 * np.pi / 10), 10)
    assert result["causal"] is False and len(result["residual"]) == 100


def test_image_features_have_fixed_size_and_exact_fusion():
    pytest.importorskip("skimage")
    images = np.random.default_rng(4).random((3, 16, 16, 3))
    values = ImageFeatures().transform(images)
    assert values.shape[0] == 3 and np.isfinite(values).all()
    a = signal(np.ones((3, 1)))
    b = SignalBatch(
        np.arange(3), values, tuple(f"image_{i}" for i in range(values.shape[1]))
    )
    combined = fuse_aligned(a, b)
    assert combined.values.shape[1] == values.shape[1] + 1
    with pytest.raises(ValueError):
        fuse_aligned(a, SignalBatch([1, 2, 3], values, b.channels))


def test_flatline_is_a_candidate_and_stale_data_remains_visible():
    b = signal(np.ones(12))
    policy = QualityPolicy(maximum_age_s=2, flatline_samples=5)
    flags = policy.inspect(b, arrival_time_s=b.time_s + 5)
    reasons = flags[-1]["channels"][0]["reasons"]
    assert (
        "stale" in reasons and "flatline_candidate_requires_process_context" in reasons
    )


def test_arima_is_causal_under_prefix_extension():
    pytest.importorskip("statsmodels")
    x = np.random.default_rng(3).normal(size=(60, 1))
    model = Monitor(create_detector("arima", maxiter=30), threshold=3).fit(
        signal(x[:40])
    )
    full = model.score(signal(x[40:]))
    prefix = model.score(signal(x[40:50]))
    np.testing.assert_allclose(full.scores[:10], prefix.scores, atol=1e-6)


def test_dynamic_pca_lag_embedding_preserves_prefix_and_warmup():
    rng = np.random.default_rng(5)
    train = signal(rng.normal(size=(60, 3)))
    test = signal(rng.normal(size=(20, 3)))
    model = Monitor(create_detector("dynamic_pca", window=5), threshold=3).fit(train)
    result = model.score(test)
    assert not result.valid[:4].any() and result.valid[4:].all()
    np.testing.assert_allclose(
        result.scores[:10],
        model.score(test.subset(slice(0, 10))).scores,
        equal_nan=True,
    )


def test_matrix_profile_uses_only_frozen_reference_windows():
    pytest.importorskip("stumpy")
    x = np.sin(np.arange(30) * 0.3)[:, None]
    model = Monitor(
        create_detector("matrix_profile", window=5, max_reference_samples=3),
        threshold=1,
    ).fit(signal(x[:20]))
    a = model.score(signal(x[20:]))
    b = model.score(signal(x[20:27]))
    np.testing.assert_allclose(a.scores[:7], b.scores, equal_nan=True, atol=1e-5)
