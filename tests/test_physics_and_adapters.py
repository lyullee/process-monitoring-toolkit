import numpy as np
import pytest
from process_monitoring.adapters import (
    ChannelMapping,
    to_si,
    from_h2station,
    prism_frame,
)
from process_monitoring.thermo import CoolPropFeatures, mass_inventory_residual
from process_monitoring.datasets import load_csv


def test_pressure_basis_and_temperature_units_are_explicit():
    with pytest.raises(ValueError):
        to_si(1, "bar", quantity="pressure")
    assert (
        to_si(
            1,
            "bar",
            quantity="pressure",
            pressure_basis="gauge",
            ambient_pressure_pa=100000,
        )
        == 200000
    )
    assert to_si(20, "degC", quantity="temperature") == 293.15
    with pytest.raises(ValueError):
        to_si(20, "bar", quantity="temperature")


def test_mass_residual_detects_an_unaccounted_loss():
    time = np.arange(5, dtype=float)
    mass = 10 + time * 2
    np.testing.assert_allclose(
        mass_inventory_residual(time, mass, np.full(5, 3), np.ones(5))[1:], 0
    )
    mass[3:] -= 0.2
    assert mass_inventory_residual(time, mass, np.full(5, 3), np.ones(5))[
        3
    ] == pytest.approx(-0.2)


def test_coolprop_density_matches_independent_property_call():
    cp = pytest.importorskip("CoolProp.CoolProp")
    state = CoolPropFeatures("Hydrogen").state(2e6, 300)
    assert state.density_kg_m3 == pytest.approx(
        cp.PropsSI("Dmass", "P", 2e6, "T", 300, "Hydrogen")
    )
    values, valid, errors = CoolPropFeatures().transform(
        [2e6, -1], [300, 300], on_error="mask"
    )
    assert valid.tolist() == [True, False] and 1 in errors


def test_h2station_adapter_drops_injected_fault_truth_and_preserves_bad_quality():
    mapping = [ChannelMapping("PT", "tank_p", "pressure", "MPa", "absolute", "tank")]
    frames = [
        {
            "time_s": 0,
            "signals": {
                "PT": {
                    "value": 1,
                    "unit": "MPa",
                    "quality": "GOOD",
                    "origin": "SIMULATED_SENSOR_BIAS",
                }
            },
            "modes": {"station.scenario_active": True},
        },
        {"time_s": 1, "signals": {"PT": {"value": 2, "unit": "MPa", "quality": "BAD"}}},
    ]
    batch = from_h2station(frames, mapping)
    assert batch.channels == ("tank_p",) and batch.values[0, 0] == 1e6
    assert not batch.valid[1, 0] and "station.scenario_active" not in batch.metadata
    out = prism_frame(batch, 0, mapping, stream_id="a", sequence=0, arrival_time_s=0)
    assert out["origin"] == "model_prediction" and out["values"]["PT"]["unit"] == "Pa"


def test_csv_targets_cannot_be_selected_as_signal_features(tmp_path):
    path = tmp_path / "signals.csv"
    path.write_text("t,x,label\n0,2,0\n1,5,1\n")
    with pytest.raises(ValueError):
        load_csv(path, channels=["x", "label"], time_column="t", label_column="label")
    dataset = load_csv(path, channels=["x"], time_column="t", label_column="label")
    assert dataset.batch.values.shape == (2, 1) and dataset.labels.tolist() == [0, 1]
