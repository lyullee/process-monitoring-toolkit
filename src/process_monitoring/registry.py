"""Discoverable executable registry; optional dependencies load only on demand."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from .detectors.base import Detector


@dataclass(frozen=True)
class DetectorSpec:
    name: str
    family: str
    training: str
    extra: str | None = None
    temporal: bool = False


_SPECS = {}
_CUSTOM = {}


def _add(names, family, training="normal", extra=None, temporal=False):
    for name in names.split():
        _SPECS[name] = DetectorSpec(name, family, training, extra, temporal)


_add("bounds", "engineering", "none")
_add("fuzzy_rules", "engineering", "none")
_add("robust_z zscore ewma cusum gaussian seasonal", "statistics")
_add("distribution_tail", "statistics")
_add(
    "pca fuzzy_cmeans kmedoids isolation_forest one_class_svm lof knn_distance kmeans gmm ard bayesian_ridge ridge_residual",
    "classical",
)
_add("genetic_kmeans genetic_fuzzy_cmeans", "classical")
_add("incremental_pca sgd_one_class_svm", "incremental")
_add(
    "random_forest extra_trees decision_tree svc knn_classifier mlp_classifier hist_gradient_boosting",
    "classification",
    "labeled",
)
_add(
    "ecod copod hbos abod loda sod sos loci cblof feature_bagging pca_pyod rod inne",
    "modern_library",
    extra="pyod",
)
_add("arima", "forecasting", extra="statistics")
_add("lag_ridge lag_ard lag_bayesian_ridge", "forecasting", temporal=True)
_add(
    "autoencoder sparse_autoencoder denoising_autoencoder vae gan diffusion",
    "neural",
    extra="deep",
)
_add(
    "rnn lstm gru cnn tcn transformer cnn_lstm lstm_autoencoder graph_conv graph_attention graphsage conv_lstm",
    "temporal_neural",
    extra="deep",
    temporal=True,
)
_add("matrix_profile", "subsequence", extra="matrix-profile", temporal=True)
_add("deep_graph_infomax", "temporal_neural", extra="deep", temporal=True)
_add("resnet", "temporal_neural", extra="deep", temporal=True)
_add("dynamic_pca", "subspace_temporal", temporal=True)
_add("xgboost", "classification", "labeled", extra="boosting")


def list_detectors():
    return [asdict(s) for s in _SPECS.values()]


def register_detector(spec: DetectorSpec, factory):
    if spec.name in _SPECS:
        raise ValueError("detector name already registered")
    _SPECS[spec.name] = spec
    _CUSTOM[spec.name] = factory


def _create_detector(name, **parameters):
    if name not in _SPECS:
        raise ValueError(f"unknown detector {name!r}; use list_detectors()")
    if name in _CUSTOM:
        instance = _CUSTOM[name](**parameters)
        if not isinstance(instance, Detector):
            raise TypeError("custom detector must implement Detector")
        return instance
    if name == "dynamic_pca":
        from .detectors.dynamic_pca import DynamicPCADetector

        return DynamicPCADetector(**parameters)
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as e:
            raise ImportError("Install process-monitoring-toolkit[boosting]") from e
        from .detectors.classical import EstimatorDetector

        normal = parameters.pop("normal_label", 0)
        options = {
            "n_estimators": 100,
            "max_depth": 3,
            "random_state": 0,
            "n_jobs": 1,
            **parameters,
        }
        return EstimatorDetector(
            XGBClassifier(**options), scoring="classifier", normal_label=normal
        )
    if name == "deep_graph_infomax":
        from .detectors.graph_infomax import GraphInfomaxDetector

        return GraphInfomaxDetector(**parameters)
    if name in {"incremental_pca", "sgd_one_class_svm"}:
        from .detectors.online import IncrementalPCADetector, SGDOneClassDetector

        return (
            IncrementalPCADetector if name == "incremental_pca" else SGDOneClassDetector
        )(**parameters)
    from .detectors.statistical import (
        BoundsDetector,
        ZScoreDetector,
        AccumulationDetector,
        GaussianDetector,
        SeasonalResidualDetector,
        DistributionTailDetector,
        FuzzyRuleDetector,
    )

    if name == "bounds":
        return BoundsDetector(**parameters)
    if name == "fuzzy_rules":
        return FuzzyRuleDetector(**parameters)
    if name == "distribution_tail":
        return DistributionTailDetector(**parameters)
    if name in {"robust_z", "zscore"}:
        return ZScoreDetector(robust=name == "robust_z", **parameters)
    if name in {"ewma", "cusum"}:
        return AccumulationDetector(kind=name, **parameters)
    if name == "gaussian":
        return GaussianDetector(**parameters)
    if name == "seasonal":
        return SeasonalResidualDetector(**parameters)
    from .detectors.classical import (
        PCADetector,
        FuzzyCMeansDetector,
        MedoidDetector,
        BayesianRegressionDetector,
        GeneticClusterDetector,
        PYOD_MODELS,
        pyod_detector,
        sklearn_detector,
    )

    if name == "pca":
        return PCADetector(**parameters)
    if name == "fuzzy_cmeans":
        return FuzzyCMeansDetector(**parameters)
    if name == "kmedoids":
        return MedoidDetector(**parameters)
    if name in {"genetic_kmeans", "genetic_fuzzy_cmeans"}:
        return GeneticClusterDetector(
            fuzzy=name == "genetic_fuzzy_cmeans", **parameters
        )
    if name in {"ard", "bayesian_ridge", "ridge_residual"}:
        return BayesianRegressionDetector(
            estimator="ridge" if name == "ridge_residual" else name, **parameters
        )
    if name in PYOD_MODELS:
        return pyod_detector(name, **parameters)
    if name == "arima":
        from .detectors.temporal import ARIMADetector

        return ARIMADetector(**parameters)
    if name.startswith("lag_"):
        from .detectors.temporal import LagRegressionDetector

        return LagRegressionDetector(kind=name[4:], **parameters)
    if name == "matrix_profile":
        from .detectors.temporal import MatrixProfileDetector

        return MatrixProfileDetector(**parameters)
    if _SPECS[name].extra == "deep":
        if name == "diffusion":
            from .detectors.diffusion import DiffusionDetector

            return DiffusionDetector(**parameters)
        from .detectors.neural import AutoencoderDetector, SequenceDetector, GANDetector

        if name == "gan":
            return GANDetector(**parameters)
        variants = {
            "autoencoder": "dense",
            "sparse_autoencoder": "sparse",
            "denoising_autoencoder": "denoising",
            "vae": "variational",
        }
        if name in variants:
            return AutoencoderDetector(variant=variants[name], **parameters)
        return SequenceDetector(architecture=name, **parameters)
    return sklearn_detector(name, **parameters)


def create_detector(name, **parameters):
    """Construct a configured detector and retain the caller's recipe."""
    from copy import deepcopy

    detector = _create_detector(name, **parameters)
    detector.registry_name = name
    detector.registry_parameters = deepcopy(parameters)
    return detector
