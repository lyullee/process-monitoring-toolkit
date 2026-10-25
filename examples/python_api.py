"""A reproducible demonstration using project-authored synthetic signals."""

import numpy as np
from process_monitoring import SignalBatch, Monitor, create_detector
from process_monitoring.features import WindowFeatures

rng = np.random.default_rng(42)


def signals(n, shift=0):
    return SignalBatch(
        np.arange(n, dtype=float),
        rng.normal(size=(n, 3)) + shift,
        ("pressure", "temperature", "flow"),
        origin="synthetic",
    )


monitor = Monitor(
    create_detector("isolation_forest", n_estimators=100, random_state=42),
    WindowFeatures(window=8, statistics=("mean", "std")),
)
monitor.fit(signals(400))
monitor.calibrate(signals(200), false_alarm_fraction=0.02)
result = monitor.score(signals(100, shift=3))
print(
    {
        "usable_rows": int(result.valid.sum()),
        "alarm_rows": int(result.alarms.sum()),
        "origin": result.metadata["origin"],
    }
)
