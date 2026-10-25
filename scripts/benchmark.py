"""Frozen exploratory process-data comparisons with recorded split identities."""

from __future__ import annotations
import hashlib, json, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from process_monitoring import SignalBatch, Monitor, create_detector
from process_monitoring.datasets import (
    load_hydraulic,
    load_metropt3,
    load_ai4i,
    load_gas_turbine,
    load_water_treatment,
    load_secom,
)
from process_monitoring.features import WindowFeatures
from process_monitoring.evaluation import evaluate
from process_monitoring.preprocessing import TrainingMedianImputer
from process_monitoring.provenance import source_fingerprint, environment_record
from process_monitoring.detectors.base import Detector

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw"
OUT = ROOT / "research/benchmarks"
OUT.mkdir(parents=True, exist_ok=True)
RESULTS = []
SOURCE = source_fingerprint(ROOT)
ENVIRONMENT = environment_record()


class ReferenceBudget(Detector):
    """Select completed training features; preserve source-window continuity."""

    def __init__(self, detector, maximum_rows=512):
        if maximum_rows < 2 or detector.sequence or detector.training != "normal":
            raise ValueError(
                "a normal-reference matrix detector and positive budget required"
            )
        self.detector, self.maximum_rows = detector, maximum_rows

    def fit(self, x, y=None):
        self.selected_indices = np.linspace(
            0, len(x) - 1, min(len(x), self.maximum_rows), dtype=int
        )
        self.detector.fit(x[self.selected_indices])
        return self

    def score_samples(self, x):
        return self.detector.score_samples(x)


def fingerprint(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def run_case(dataset, split, models, *, recipe, features=None, time_is_physical=False):
    batch, y = dataset.batch, dataset.labels
    train, cal, test = [np.asarray(x, dtype=int) for x in split]
    if any(set(a) & set(b) for a, b in [(train, cal), (train, test), (cal, test)]):
        raise ValueError("partitions overlap")
    if (
        set(batch.episodes[train]) & set(batch.episodes[test])
        and recipe.get("partition_unit") == "experiment"
    ):
        raise ValueError("experiments overlap")
    for name, params in models:
        start = time.perf_counter()
        record = {
            "dataset": dataset.metadata["dataset"],
            "detector": name,
            "parameters": params,
            "recipe": recipe,
            "splits": {
                k: {"rows": len(ids), "sha256": fingerprint(ids)}
                for k, ids in zip(["train", "calibration", "test"], split)
            },
        }
        try:
            detector = create_detector(name, **params)
            record["effective_features"] = (
                {"kind": "raw_sequence", "window": getattr(detector, "window", None)}
                if detector.sequence
                else asdict(features or WindowFeatures())
            )
            fit_ids = (
                train
                if detector.training == "labeled"
                else train[y[train] == 0]
                if y is not None
                else train
            )
            if name in {"ecod", "copod"}:
                detector = ReferenceBudget(detector)
                record["reference_budget"] = {
                    "maximum_rows": 512,
                    "selection": "deterministic_evenly_spaced_completed_normal_training_features_after_windowing_and_train_scaling",
                    "reason": "bounded frozen-reference query cost; fewer references than the other models",
                }
            cal_ids = cal[y[cal] == 0] if y is not None else cal
            fit = batch.subset(np.sort(fit_ids))
            calibration = batch.subset(np.sort(cal_ids))
            testing = batch.subset(np.sort(test))
            record.update(
                fitted_rows=len(fit_ids),
                normal_calibration_rows=len(cal_ids),
                fitted_indices_sha256=fingerprint(np.sort(fit_ids)),
            )
            model = Monitor(detector, features=features or WindowFeatures()).fit(
                fit, None if detector.training != "labeled" else y[np.sort(fit_ids)]
            )
            if isinstance(detector, ReferenceBudget):
                _, usable = model.features.transform(fit)
                endpoints = np.flatnonzero(usable)[detector.selected_indices]
                record["detector_reference_rows"] = len(endpoints)
                record["reference_endpoint_indices_sha256"] = fingerprint(
                    np.sort(fit_ids)[endpoints]
                )
            model.calibrate(calibration, false_alarm_fraction=0.05)
            result = model.score(testing)
            if y is not None:
                record["metrics"] = evaluate(
                    result,
                    y[np.sort(test)],
                    episodes=testing.episodes,
                    max_gap_s=1800,
                    label_kind=recipe["label_kind"],
                    time_is_physical=time_is_physical,
                )
            else:
                record["metrics"] = {
                    "rows": len(test),
                    "valid_rows": int(result.valid.sum()),
                    "alarm_fraction": float(result.alarms[result.valid].mean()),
                    "fault_detection_accuracy": None,
                    "reason": "no fault ground truth in these distributed records",
                }
            record.update(
                status="executed",
                threshold=float(model.threshold),
                elapsed_s=time.perf_counter() - start,
            )
        except Exception as error:
            record.update(
                status="failed",
                error=f"{type(error).__name__}: {error}",
                elapsed_s=time.perf_counter() - start,
            )
        RESULTS.append(record)
        (OUT / "results.json").write_text(
            json.dumps(
                {
                    "schema": "process-monitoring.benchmark.v1",
                    "seed": 20261025,
                    "exploratory": True,
                    "campaign_complete": False,
                    "source_fingerprint": SOURCE,
                    "environment": ENVIRONMENT,
                    "benchmark_script_sha256": hashlib.sha256(
                        Path(__file__).read_bytes()
                    ).hexdigest(),
                    "runs": RESULTS,
                },
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    k: record[k]
                    for k in ["dataset", "detector", "status", "elapsed_s", "error"]
                    if k in record
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    models = [
        ("robust_z", {}),
        ("pca", {}),
        ("isolation_forest", {"n_estimators": 100, "random_state": 20261025}),
        ("hbos", {}),
        ("ecod", {}),
        ("copod", {}),
    ]
    with threadpool_limits(limits=1):
        hydraulic = load_hydraulic(DATA)
        indices = np.arange(len(hydraulic.labels))
        train, temp = train_test_split(
            indices, test_size=0.4, stratify=hydraulic.labels, random_state=20261025
        )
        cal, test = train_test_split(
            temp, test_size=0.5, stratify=hydraulic.labels[temp], random_state=20261025
        )
        run_case(
            hydraulic,
            (train, cal, test),
            models
            + [
                ("random_forest", {"random_state": 20261025}),
                ("xgboost", {"random_state": 20261025}),
            ],
            recipe={
                "partition_unit": "experiment",
                "split": "stratified_independent_cycles_not_temporal_generalization",
                "label_kind": "cycle_condition",
                "limitation": "only 21 fully nominal cycles; 4-5 normal calibration/test cycles yield unstable tail estimates; fault prevalence is high",
            },
        )
        ai = load_ai4i(DATA)
        n = len(ai.labels)
        a = int(n * 0.6)
        b = int(n * 0.8)
        run_case(
            ai,
            (np.arange(a), np.arange(a, b), np.arange(b, n)),
            models + [("random_forest", {"random_state": 20261025})],
            recipe={
                "partition_unit": "record",
                "split": "ordered_record_60_20_20",
                "label_kind": "synthetic_record",
                "limitation": "synthetic data; record order is not physical elapsed time",
            },
        )
        metro = load_metropt3(
            DATA,
            stride=60,
            channels=(
                "TP2",
                "TP3",
                "H1",
                "DV_pressure",
                "Reservoirs",
                "Oil_temperature",
                "Motor_current",
            ),
        )
        import pandas as pd

        first = pd.Timestamp(metro.metadata["first_timestamp"])
        train_end = (pd.Timestamp("2020-03-01") - first).total_seconds()
        cal_end = (pd.Timestamp("2020-04-01") - first).total_seconds()
        t = metro.batch.time_s
        run_case(
            metro,
            (
                np.flatnonzero(t < train_end),
                np.flatnonzero((t >= train_end) & (t < cal_end)),
                np.flatnonzero(t >= cal_end),
            ),
            models
            + [
                ("lag_ridge", {"window": 8}),
                (
                    "autoencoder",
                    {"epochs": 5, "hidden": 16, "latent": 4, "seed": 20261025},
                ),
            ],
            recipe={
                "partition_unit": "time",
                "split": "February_fit_March_calibration_April_onward_test",
                "label_kind": "maintenance_report_interval",
                "limitation": "absence of a report is only a proxy normal label; interval starts are not precise fault onsets; stride=60",
            },
            features=WindowFeatures(
                window=4, statistics=("mean", "std"), max_gap_s=1800
            ),
            time_is_physical=True,
        )
        for dataset in [
            load_gas_turbine(DATA),
            load_water_treatment(DATA),
            load_secom(DATA),
        ]:
            n = len(dataset.batch.time_s)
            a = int(n * 0.6)
            b = int(n * 0.8)
            reference = (
                dataset.batch.values[:a]
                if dataset.labels is None
                else dataset.batch.values[:a][dataset.labels[:a] == 0]
            )
            imputer = TrainingMedianImputer().fit(reference)
            values = imputer.transform(dataset.batch.values)
            original = dataset.batch
            names = tuple(np.asarray(original.channels)[imputer.keep])
            dataset.batch = SignalBatch(
                original.time_s,
                values,
                names,
                episodes=original.episodes,
                origin=original.origin,
                metadata=original.metadata,
            )
            selected_models = models[:3]
            if dataset.metadata["dataset"] == "secom":
                selected_models = [
                    ("pca", {}),
                    ("random_forest", {"random_state": 20261025}),
                ]
            run_case(
                dataset,
                (np.arange(a), np.arange(a, b), np.arange(b, n)),
                selected_models,
                recipe={
                    "partition_unit": "ordered_record",
                    "split": "60_20_20",
                    "label_kind": "manufacturing_pass_fail"
                    if dataset.labels is not None
                    else "unlabeled",
                    "preprocessing": "train-only median imputation; all-missing training columns removed",
                    "limitation": "no event-onset claim; unlabeled archives only support execution/drift screening",
                },
            )
    completed = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    completed["campaign_complete"] = True
    (OUT / "results.json").write_text(
        json.dumps(completed, indent=2, allow_nan=False), encoding="utf-8"
    )
