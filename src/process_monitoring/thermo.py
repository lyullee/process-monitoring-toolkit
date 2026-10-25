"""CoolProp-backed state features with explicit pressure basis and phase failures."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ThermodynamicState:
    fluid: str
    pressure_pa: float
    temperature_k: float
    density_kg_m3: float
    enthalpy_j_kg: float
    internal_energy_j_kg: float
    entropy_j_kg_k: float
    compressibility: float
    phase: str


class CoolPropFeatures:
    def __init__(self, fluid="Hydrogen", backend="HEOS"):
        if backend not in {"HEOS", "IF97", "INCOMP"}:
            raise ValueError("declare a supported open backend")
        self.fluid, self.backend = fluid, backend

    def state(self, pressure_pa, temperature_k):
        from CoolProp.CoolProp import PropsSI, PhaseSI

        if (
            not np.isfinite([pressure_pa, temperature_k]).all()
            or min(pressure_pa, temperature_k) <= 0
        ):
            raise ValueError(
                "finite positive absolute pressure and temperature required"
            )
        fluid = f"{self.backend}::{self.fluid}"
        properties = [
            PropsSI(key, "P", pressure_pa, "T", temperature_k, fluid)
            for key in ["Dmass", "Hmass", "Umass", "Smass", "Z"]
        ]
        if not np.isfinite(properties).all():
            raise ValueError("property backend returned nonfinite state")
        return ThermodynamicState(
            self.fluid,
            float(pressure_pa),
            float(temperature_k),
            *map(float, properties),
            PhaseSI("P", pressure_pa, "T", temperature_k, fluid),
        )

    def transform(self, pressure_pa, temperature_k, *, on_error="raise"):
        if on_error not in {"raise", "mask"}:
            raise ValueError("on_error must be raise or mask")
        pressure, temp = np.broadcast_arrays(
            np.asarray(pressure_pa, float), np.asarray(temperature_k, float)
        )
        out = np.full((pressure.size, 5), np.nan)
        errors = {}
        for i, (p, t) in enumerate(zip(pressure.ravel(), temp.ravel())):
            try:
                s = self.state(p, t)
                out[i] = [
                    s.density_kg_m3,
                    s.enthalpy_j_kg,
                    s.internal_energy_j_kg,
                    s.entropy_j_kg_k,
                    s.compressibility,
                ]
            except (ValueError, RuntimeError) as e:
                if on_error == "raise":
                    raise
                errors[i] = str(e)
        return out, np.isfinite(out).all(axis=1), errors

    def state_from(self, input_one, value_one, input_two, value_two):
        """Use an explicit independent state pair, including P/Q or P/Hmass."""
        from CoolProp.CoolProp import PropsSI, PhaseSI

        allowed = {"P", "T", "Hmass", "Umass", "Dmass", "Q", "Smass"}
        if (
            input_one not in allowed
            or input_two not in allowed
            or input_one == input_two
            or not np.isfinite([value_one, value_two]).all()
        ):
            raise ValueError("two distinct supported finite state inputs required")
        for key, value in [(input_one, value_one), (input_two, value_two)]:
            if key in {"P", "T", "Dmass"} and value <= 0:
                raise ValueError("absolute state input must be positive")
            if key == "Q" and not 0 <= value <= 1:
                raise ValueError("vapor quality must lie in [0,1]")
        fluid = f"{self.backend}::{self.fluid}"
        values = [
            PropsSI(key, input_one, value_one, input_two, value_two, fluid)
            for key in ["P", "T", "Dmass", "Hmass", "Umass", "Smass", "Z"]
        ]
        if not np.isfinite(values).all():
            raise ValueError("backend state could not be resolved")
        return ThermodynamicState(
            self.fluid,
            *map(float, values),
            PhaseSI(input_one, value_one, input_two, value_two, fluid),
        )


def mass_inventory_residual(time_s, mass_kg, inflow_kg_s, outflow_kg_s):
    """Interval mass change minus trapezoidal boundary flows, returned in kg.

    Includes the measured interval endpoint and is available only after that
    endpoint. The caller must supply every relevant inflow and outflow.
    """
    t, m, inc, out = [
        np.asarray(a, float) for a in [time_s, mass_kg, inflow_kg_s, outflow_kg_s]
    ]
    if (
        any(a.shape != t.shape for a in [m, inc, out])
        or t.ndim != 1
        or len(t) < 2
        or not np.isfinite(np.stack([t, m, inc, out])).all()
        or (np.diff(t) <= 0).any()
    ):
        raise ValueError(
            "aligned finite arrays and a strictly increasing clock required"
        )
    flow = inc - out
    residual = np.full(len(t), np.nan)
    residual[1:] = np.diff(m) - 0.5 * (flow[1:] + flow[:-1]) * np.diff(t)
    return residual


def predicted_measurement_residual(observed, predicted, *, uncertainty=None):
    a, b = np.asarray(observed, float), np.asarray(predicted, float)
    if a.shape != b.shape:
        raise ValueError("observed and predicted arrays must align")
    residual = a - b
    if uncertainty is not None:
        u = np.asarray(uncertainty, float)
        if not np.isfinite(u).all() or (u <= 0).any():
            raise ValueError("positive finite uncertainty required")
        residual = residual / u
    return residual


def energy_inventory_residual(
    time_s,
    internal_energy_j,
    inflow_kg_s,
    inlet_enthalpy_j_kg,
    outflow_kg_s,
    outlet_enthalpy_j_kg,
    heat_rate_w,
    shaft_power_into_cv_w=0.0,
):
    """Interval energy closure; heat and shaft work are positive into the volume."""
    arrays = np.broadcast_arrays(
        *[
            np.asarray(a, float)
            for a in [
                time_s,
                internal_energy_j,
                inflow_kg_s,
                inlet_enthalpy_j_kg,
                outflow_kg_s,
                outlet_enthalpy_j_kg,
                heat_rate_w,
                shaft_power_into_cv_w,
            ]
        ]
    )
    t, u, mi, hi, mo, ho, q, w = arrays
    if (
        t.ndim != 1
        or len(t) < 2
        or not np.isfinite(np.stack(arrays)).all()
        or (np.diff(t) <= 0).any()
    ):
        raise ValueError("finite aligned interval measurements required")
    rate = mi * hi - mo * ho + q + w
    out = np.full(len(t), np.nan)
    out[1:] = np.diff(u) - 0.5 * (rate[1:] + rate[:-1]) * np.diff(t)
    return out
