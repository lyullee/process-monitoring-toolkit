import numpy as np
import pytest
from process_monitoring import Monitor, SignalBatch, create_detector


def signal(x):
    return SignalBatch(
        np.arange(len(x), dtype=float), x, tuple(f"x{i}" for i in range(x.shape[1]))
    )


@pytest.mark.parametrize("name", ["incremental_pca", "sgd_one_class_svm"])
def test_incremental_updates_require_normal_confirmation_and_recalibration(name):
    rng = np.random.default_rng(4)
    a = signal(rng.normal(size=(80, 4)))
    b = signal(rng.normal(size=(30, 4)))
    model = Monitor(create_detector(name)).fit(a).calibrate(b)
    with pytest.raises(ValueError):
        model.partial_fit(b)
    model.partial_fit(b, normal_confirmed=True)
    with pytest.raises(ValueError):
        model.score(b)
    model.calibrate(b)
    assert model.score(b).valid.all()


def test_autoencoder_warm_start_retains_scale_and_invalidates_threshold():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    rng = np.random.default_rng(2)
    a = signal(rng.normal(size=(30, 3)))
    b = signal(rng.normal(size=(20, 3)))
    model = (
        Monitor(
            create_detector(
                "autoencoder", epochs=1, warm_start=True, hidden=8, latent=2
            )
        )
        .fit(a)
        .calibrate(b)
    )
    center = model.detector.center.copy()
    weights = model.detector.encoder[0].weight.detach().numpy().copy()
    scaler_mean = model.scaler.mean_.copy()
    model.fit(b)
    np.testing.assert_array_equal(center, model.detector.center)
    np.testing.assert_array_equal(scaler_mean, model.scaler.mean_)
    assert not np.array_equal(
        weights, model.detector.encoder[0].weight.detach().numpy()
    )
    assert model.threshold is None


def test_diffusion_scores_are_repeatable_and_query_prefix_independent(tmp_path):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    rng = np.random.default_rng(5)
    a = signal(rng.normal(size=(32, 3)))
    b = signal(rng.normal(size=(8, 3)))
    model = Monitor(
        create_detector("diffusion", hidden=8, steps=8, epochs=2, batch_size=8),
        threshold=2,
    ).fit(a)
    full = model.score(b).scores
    part = model.score(b.subset(slice(0, 4))).scores
    np.testing.assert_allclose(full[:4], part, atol=1e-6)
    model.save(tmp_path / "diffusion.pkl")
    np.testing.assert_allclose(
        full, Monitor.load(tmp_path / "diffusion.pkl").score(b).scores
    )
