import hashlib, json, zipfile
import numpy as np
import pytest
from process_monitoring import SignalBatch, Monitor, create_detector
from process_monitoring.datasets import _archive
from process_monitoring.provenance import monitor_recipe
from process_monitoring.thermo import CoolPropFeatures, energy_inventory_residual
from process_monitoring.adapters import (
    ChannelMapping,
    from_h2station,
    saga_sensor_request,
)


def test_loader_detects_mutated_archive(tmp_path):
    folder = tmp_path / "example"
    folder.mkdir()
    path = folder / "source.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("values.txt", "1 2 3")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "manifest.json").write_text(
        json.dumps({"status": "downloaded_verified", "sha256": digest})
    )
    with _archive(tmp_path, "example") as z:
        assert z.read("values.txt") == b"1 2 3"
    path.write_bytes(path.read_bytes() + b"mutation")
    with pytest.raises(ValueError, match="hash"):
        _archive(tmp_path, "example")


def test_saved_artifact_hash_is_checked_before_loading(tmp_path):
    batch = SignalBatch(np.arange(10), np.arange(10)[:, None], ("x",))
    model = Monitor(create_detector("zscore"), threshold=2).fit(batch)
    path = tmp_path / "nested" / "model.pkl"
    model.save(path)
    assert path.with_suffix(".pkl.recipe.json").exists()
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="hash"):
        Monitor.load(path)


def test_recipe_records_named_model_parameters_and_normalization():
    batch = SignalBatch(np.arange(10), np.arange(10)[:, None], ("x",))
    model = Monitor(create_detector("zscore", scale_floor=0.01), threshold=2).fit(batch)
    recipe = monitor_recipe(model)
    assert recipe["detector"]["registry_name"] == "zscore"
    assert recipe["detector"]["parameters"]["scale_floor"] == 0.01
    json.dumps(recipe, allow_nan=False)


def test_energy_ledger_closes_and_exposes_missing_heat():
    time = np.arange(5, dtype=float)
    residual = energy_inventory_residual(time, 100 + time * 25, 1, 40, 1, 20, 5)
    np.testing.assert_allclose(residual[1:], 0)
    residual = energy_inventory_residual(time, 100 + time * 25, 1, 40, 1, 20, 0)
    np.testing.assert_allclose(residual[1:], 5)


def test_coolprop_pressure_quality_state_resolves_two_phase_inventory():
    pytest.importorskip("CoolProp")
    state = CoolPropFeatures("Water").state_from("P", 101325, "Q", 0.5)
    assert state.temperature_k == pytest.approx(373.1243, abs=0.02)
    assert state.phase == "twophase" and state.density_kg_m3 > 0


def test_old_good_quality_signal_is_rejected_by_age():
    frames = [
        {
            "time_s": 10,
            "signals": {
                "PT": {"value": 1, "unit": "bar", "quality": "GOOD", "time_s": 0}
            },
        }
    ]
    mappings = [
        ChannelMapping("PT", "p", "pressure", "bar", "absolute", maximum_age_s=2)
    ]
    batch = from_h2station(frames, mappings)
    assert not batch.valid[0, 0]


def test_saga_explanation_payload_carries_frozen_numerical_result():
    batch = SignalBatch(
        np.arange(3),
        np.array([[0.0], [1.0], [8.0]]),
        ("PT",),
        ("Pa",),
        origin="synthetic",
    )
    result = Monitor(create_detector("bounds", upper=3)).fit(batch).score(batch)
    payload = saga_sensor_request(batch, 2, result, sensor_id="PT")
    assert payload["context"]["monitoring_result"]["alarm"]
    assert not payload["context"]["physical_control_actions"]
