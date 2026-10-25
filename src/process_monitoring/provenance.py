"""Small, inspectable reproducibility records without collecting raw process data."""

from __future__ import annotations
from dataclasses import asdict
import hashlib, importlib.metadata, json, platform
from pathlib import Path
import numpy as np


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def source_fingerprint(root):
    root = Path(root)
    files = {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted((root / "src").rglob("*.py"))
    }
    digest = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "schema": "process-monitoring.source-fingerprint.v1",
        "sha256": digest,
        "files": files,
    }


def environment_record():
    names = [
        "process-monitoring-toolkit",
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "CoolProp",
        "statsmodels",
        "pyod",
        "combo",
        "torch",
        "stumpy",
        "scikit-image",
        "pytest",
        "ruff",
        "pydantic",
        "xgboost",
    ]
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": versions,
    }


def monitor_recipe(monitor):
    return jsonable(
        {
            "schema": "process-monitoring.recipe.v1",
            "detector": monitor.detector.get_config(),
            "features": asdict(monitor.features),
            "temporal_uses_raw_sequence": monitor.detector.sequence,
            "normalize": monitor.normalize,
            "threshold": monitor.threshold,
            "channels": getattr(monitor, "channels", None),
            "units": getattr(monitor, "units", None),
            "calibration": getattr(monitor, "calibration", None),
            "environment": environment_record(),
        }
    )
