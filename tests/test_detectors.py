import numpy as np
import pytest
from process_monitoring import SignalBatch, Monitor, create_detector, list_detectors


def signal(x):
    return SignalBatch(
        np.arange(len(x), dtype=float), x, tuple(f"x{i}" for i in range(x.shape[1]))
    )


CLASSICAL = [
    "robust_z",
    "zscore",
    "ewma",
    "cusum",
    "gaussian",
    "seasonal",
    "pca",
    "fuzzy_cmeans",
    "kmedoids",
    "isolation_forest",
    "one_class_svm",
    "lof",
    "knn_distance",
    "kmeans",
    "gmm",
    "ard",
    "bayesian_ridge",
    "ridge_residual",
]


@pytest.mark.parametrize("name", CLASSICAL)
def test_classical_detectors_accept_unseen_data_with_finite_aligned_scores(name):
    rng = np.random.default_rng(9)
    train = rng.normal(size=(100, 4))
    cal = rng.normal(size=(50, 4))
    test = rng.normal(size=(20, 4))
    model = (
        Monitor(create_detector(name))
        .fit(signal(train))
        .calibrate(signal(cal), false_alarm_fraction=0.1)
    )
    result = model.score(signal(test))
    assert result.valid.all() and np.isfinite(result.scores).all()


@pytest.mark.parametrize(
    "name", [s["name"] for s in list_detectors() if s["training"] == "labeled"]
)
def test_supervised_models_require_labels_and_score_fault_probability(name):
    if name == "xgboost":
        pytest.importorskip("xgboost")
    rng = np.random.default_rng(4)
    x = rng.normal(size=(100, 4))
    y = np.repeat([0, 1], 50)
    x[y == 1] += 4
    detector = create_detector(name)
    with pytest.raises(ValueError):
        detector.fit(x)
    model = (
        Monitor(detector)
        .fit(signal(x), y)
        .calibrate(signal(x[y == 0]), false_alarm_fraction=0.1)
    )
    scores = model.score(signal(np.r_[np.zeros((4, 4)), np.ones((4, 4)) * 5])).scores
    assert scores.shape == (8,) and np.isfinite(scores).all()


@pytest.mark.parametrize(
    "name",
    [
        "ecod",
        "copod",
        "hbos",
        "abod",
        "loda",
        "sod",
        "sos",
        "loci",
        "cblof",
        "feature_bagging",
        "pca_pyod",
        "rod",
        "inne",
    ],
)
def test_pyod_adapters(name):
    pytest.importorskip("pyod")
    rng = np.random.default_rng(14)
    x = rng.normal(size=(80, 3))
    test = rng.normal(size=(8, 3))
    model = Monitor(create_detector(name), threshold=2).fit(signal(x))
    result = model.score(signal(test))
    assert result.valid.all() and result.scores.shape == (8,)
    prefix = model.score(signal(test[:4]))
    np.testing.assert_allclose(result.scores[:4], prefix.scores, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "name", ["autoencoder", "sparse_autoencoder", "denoising_autoencoder", "vae", "gan"]
)
def test_neural_matrix_detectors_retain_frozen_inference_weights(name, tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    rng = np.random.default_rng(3)
    x = rng.normal(size=(32, 4))
    test = rng.normal(size=(6, 4))
    settings = {"epochs": 2, "hidden": 8, "latent": 2, "batch_size": 8}
    if name == "gan":
        settings["latent_steps"] = 3
    model = Monitor(create_detector(name, **settings), threshold=3).fit(signal(x))
    before = model.score(signal(test)).scores
    after = model.score(signal(test)).scores
    np.testing.assert_allclose(before, after)
    model.save(tmp_path / "network.pkl")
    loaded = Monitor.load(tmp_path / "network.pkl")
    np.testing.assert_allclose(before, loaded.score(signal(test)).scores)


@pytest.mark.parametrize(
    "name",
    [s["name"] for s in list_detectors() if s["family"] == "temporal_neural"]
    + ["lag_ridge", "lag_ard", "lag_bayesian_ridge"],
)
def test_temporal_models_preserve_causality_and_warmup(name, tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    rng = np.random.default_rng(8)
    x = rng.normal(size=(40, 4))
    test = rng.normal(size=(20, 4))
    settings = {"window": 6}
    if not name.startswith("lag_"):
        settings.update(epochs=1, hidden=4, batch_size=8)
    if name.startswith("graph") or name == "deep_graph_infomax":
        settings["adjacency"] = np.eye(4).tolist()
    if name == "conv_lstm":
        settings["spatial_shape"] = (2, 2)
    model = Monitor(create_detector(name, **settings), threshold=3).fit(signal(x))
    full = model.score(signal(test))
    part = model.score(signal(test[:10]))
    assert not full.valid[:5].any() and full.valid[5:].all()
    np.testing.assert_allclose(full.scores[:10], part.scores, equal_nan=True, atol=1e-5)
    model.save(tmp_path / "temporal.pkl")
    loaded = Monitor.load(tmp_path / "temporal.pkl")
    np.testing.assert_allclose(
        full.scores, loaded.score(signal(test)).scores, equal_nan=True, atol=1e-5
    )
