"""Process monitoring with explicit signal contracts and replaceable detectors."""

from .contracts import SignalBatch, DetectionResult
from .pipeline import Monitor
from .registry import create_detector, list_detectors
from .features import WindowFeatures
from .streaming import StreamingMonitor
from .pipeline import ModeMonitor

__version__ = "0.1.0"
__all__ = [
    "SignalBatch",
    "DetectionResult",
    "Monitor",
    "create_detector",
    "list_detectors",
    "WindowFeatures",
    "StreamingMonitor",
    "ModeMonitor",
]
