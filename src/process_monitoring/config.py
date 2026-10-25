"""Versioned JSON configuration; no evaluation of arbitrary code strings."""

from __future__ import annotations
import json
from pathlib import Path
from .features import WindowFeatures
from .pipeline import Monitor
from .registry import create_detector


def monitor_from_config(config):
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text(encoding="utf-8"))
    if config.get("schema") != "process-monitoring.monitor.v1":
        raise ValueError("unsupported configuration schema")
    allowed = {"schema", "detector", "parameters", "features", "normalize", "threshold"}
    if set(config) - allowed:
        raise ValueError("unknown configuration fields")
    return Monitor(
        create_detector(config["detector"], **config.get("parameters", {})),
        WindowFeatures(**config.get("features", {})),
        normalize=config.get("normalize"),
        threshold=config.get("threshold"),
    )
