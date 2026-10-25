"""Adapters around maintained scientific libraries; no upstream source is vendored."""

from __future__ import annotations
import importlib
import numpy as np
from .base import Detector, matrix


class EstimatorDetector(Detector):
    def __init__(self, estimator, scoring="negative_score", normal_label=0):
        self.estimator, self.scoring, self.normal_label = (
            estimator,
            scoring,
            normal_label,
        )
        self.training = "labeled" if scoring == "classifier" else "normal"

    def fit(self, x, y=None):
        a = matrix(x, minimum_rows=2)
        if self.training == "labeled":
            if y is None or len(y) != len(a) or len(np.unique(y)) < 2:
                raise ValueError(
                    "supervised detectors require aligned labels with at least two classes"
                )
            if self.normal_label not in np.unique(y):
                raise ValueError("the declared normal label is absent")
            self.estimator.fit(a, y)
        else:
            self.estimator.fit(a)
        if self.scoring == "pyod_reference":
            self.reference = a.copy()
        return self

    def score_samples(self, x):
        a = matrix(x)
        if self.scoring == "classifier":
            column = list(self.estimator.classes_).index(self.normal_label)
            return 1 - self.estimator.predict_proba(a)[:, column]
        if self.scoring == "cluster":
            return self.estimator.transform(a).min(axis=1)
        if self.scoring == "distance":
            return self.estimator.kneighbors(a)[0][:, -1]
        if self.scoring == "pyod":
            return np.asarray(self.estimator.decision_function(a), dtype=float)
        if self.scoring == "pyod_querywise":
            # Some upstream empirical-score implementations join the entire
            # query batch with training data. Evaluate one query at a time so
            # adding future queries cannot change an earlier decision.
            return np.asarray(
                [self.estimator.decision_function(row[None])[0] for row in a],
                dtype=float,
            )
        if self.scoring == "pyod_reference":
            # Transductive local-density methods need a reference population.
            # Freeze that population and append only the current query.
            return np.asarray(
                [
                    self.estimator.decision_function(np.vstack([self.reference, row]))[
                        -1
                    ]
                    for row in a
                ],
                dtype=float,
            )
        return -np.asarray(self.estimator.score_samples(a), dtype=float)

    def predict_faults(self, x):
        if self.training != "labeled":
            raise ValueError("fault class prediction requires a supervised detector")
        return self.estimator.predict(matrix(x))


class PCADetector(Detector):
    def __init__(self, n_components=0.9, statistic="combined", scale_floor=1e-12):
        if statistic not in {"spe", "t2", "combined"}:
            raise ValueError("statistic must be spe, t2 or combined")
        self.n_components, self.statistic, self.scale_floor = (
            n_components,
            statistic,
            scale_floor,
        )

    def fit(self, x, y=None):
        from sklearn.decomposition import PCA

        a = matrix(x, minimum_rows=3)
        self.model = PCA(n_components=self.n_components, svd_solver="full").fit(a)
        q, t2 = self._statistics(a)
        self.qscale = max(float(q.mean()), self.scale_floor)
        self.tscale = max(float(t2.mean()), self.scale_floor)
        return self

    def _statistics(self, a):
        z = self.model.transform(a)
        q = ((a - self.model.inverse_transform(z)) ** 2).sum(axis=1)
        t2 = (z * z / np.maximum(self.model.explained_variance_, self.scale_floor)).sum(
            axis=1
        )
        return q, t2

    def score_samples(self, x):
        q, t2 = self._statistics(matrix(x))
        if self.statistic == "spe":
            return q / self.qscale
        if self.statistic == "t2":
            return t2 / self.tscale
        return q / self.qscale + t2 / self.tscale

    def contributions(self, x):
        a = matrix(x)
        return (a - self.model.inverse_transform(self.model.transform(a))) ** 2


class FuzzyCMeansDetector(Detector):
    def __init__(
        self, n_clusters=3, fuzziness=2.0, max_iter=100, tolerance=1e-5, random_state=0
    ):
        if n_clusters < 1 or fuzziness <= 1 or max_iter < 1 or tolerance <= 0:
            raise ValueError("invalid fuzzy clustering settings")
        self.n_clusters, self.fuzziness, self.max_iter = n_clusters, fuzziness, max_iter
        self.tolerance, self.random_state = tolerance, random_state

    def fit(self, x, y=None):
        from scipy.spatial.distance import cdist

        a = matrix(x, minimum_rows=self.n_clusters)
        rng = np.random.default_rng(self.random_state)
        centers = a[rng.choice(len(a), self.n_clusters, replace=False)].copy()
        for _ in range(self.max_iter):
            distance = np.maximum(cdist(a, centers), 1e-12)
            membership = distance ** (-2 / (self.fuzziness - 1))
            membership /= membership.sum(axis=1, keepdims=True)
            weights = membership**self.fuzziness
            updated = weights.T @ a / np.maximum(weights.sum(axis=0)[:, None], 1e-12)
            delta = np.max(np.abs(updated - centers))
            centers = updated
            if delta < self.tolerance:
                break
        self.centers = centers
        return self

    def score_samples(self, x):
        from scipy.spatial.distance import cdist

        return cdist(matrix(x), self.centers).min(axis=1)


class MedoidDetector(Detector):
    def __init__(self, n_clusters=3, max_iter=20, random_state=0, max_fit_samples=1000):
        self.n_clusters, self.max_iter, self.random_state, self.max_fit_samples = (
            n_clusters,
            max_iter,
            random_state,
            max_fit_samples,
        )
        if n_clusters < 1 or max_iter < 1 or max_fit_samples < n_clusters:
            raise ValueError("invalid medoid settings")

    def fit(self, x, y=None):
        from scipy.spatial.distance import cdist

        a = matrix(x, minimum_rows=self.n_clusters)
        rng = np.random.default_rng(self.random_state)
        if len(a) > self.max_fit_samples:
            a = a[rng.choice(len(a), self.max_fit_samples, replace=False)]
        distance = cdist(a, a)
        medoids = rng.choice(len(a), self.n_clusters, replace=False)
        for _ in range(self.max_iter):
            assignments = distance[:, medoids].argmin(axis=1)
            updated = medoids.copy()
            for k in range(self.n_clusters):
                members = np.flatnonzero(assignments == k)
                if len(members):
                    updated[k] = members[
                        distance[np.ix_(members, members)].sum(axis=1).argmin()
                    ]
            if np.array_equal(updated, medoids):
                break
            medoids = updated
        self.medoids = a[medoids]
        return self

    def score_samples(self, x):
        from scipy.spatial.distance import cdist

        return cdist(matrix(x), self.medoids).min(axis=1)


class GeneticClusterDetector(Detector):
    """Evolutionary centroid initialization followed by a declared local solver.

    This is a generic optimization baseline, not a reproduction of a named
    paper's hyperparameters or reported measurements.
    """

    def __init__(
        self,
        n_clusters=3,
        population=12,
        generations=10,
        mutation=0.1,
        fuzzy=False,
        random_state=0,
    ):
        if min(n_clusters, generations) < 1 or population < 4 or mutation <= 0:
            raise ValueError("invalid evolutionary settings")
        self.n_clusters, self.population, self.generations = (
            n_clusters,
            population,
            generations,
        )
        self.mutation, self.fuzzy, self.random_state = mutation, fuzzy, random_state

    def fit(self, x, y=None):
        from scipy.spatial.distance import cdist
        from sklearn.cluster import KMeans

        a = matrix(x, minimum_rows=self.n_clusters)
        rng = np.random.default_rng(self.random_state)
        population = np.stack(
            [
                a[rng.choice(len(a), self.n_clusters, replace=False)]
                for _ in range(self.population)
            ]
        )
        scale = np.maximum(a.std(axis=0), 1e-6)
        for _ in range(self.generations):
            costs = []
            for centers in population:
                distance = np.maximum(cdist(a, centers) ** 2, 1e-12)
                if self.fuzzy:
                    membership = 1 / distance
                    membership /= membership.sum(axis=1, keepdims=True)
                    costs.append(float((membership**2 * distance).sum()))
                else:
                    costs.append(float(distance.min(axis=1).sum()))
            elite = population[np.argsort(costs)[: max(2, self.population // 3)]]
            children = [elite[0].copy()]
            while len(children) < self.population:
                parents = elite[rng.choice(len(elite), 2, replace=True)]
                choice = rng.random((self.n_clusters, 1)) < 0.5
                child = (
                    np.where(choice, parents[0], parents[1])
                    + rng.normal(size=parents[0].shape) * scale * self.mutation
                )
                children.append(child)
            population = np.stack(children)
        if self.fuzzy:
            # Continue fuzzy centroid updates from the selected initialization.
            centers = elite[0]
            for _ in range(50):
                distance = np.maximum(cdist(a, centers), 1e-12)
                u = distance**-2
                u /= u.sum(axis=1, keepdims=True)
                weights = u * u
                updated = (
                    weights.T @ a / np.maximum(weights.sum(axis=0)[:, None], 1e-12)
                )
                if np.max(np.abs(updated - centers)) < 1e-5:
                    centers = updated
                    break
                centers = updated
            self.centers = centers
        else:
            self.centers = (
                KMeans(
                    n_clusters=self.n_clusters,
                    init=elite[0],
                    n_init=1,
                    random_state=self.random_state,
                )
                .fit(a)
                .cluster_centers_
            )
        return self

    def score_samples(self, x):
        from scipy.spatial.distance import cdist

        return cdist(matrix(x), self.centers).min(axis=1)


class BayesianRegressionDetector(Detector):
    """Sparse Bayesian regression residuals with an explicitly selected target."""

    def __init__(self, target_column=-1, estimator="ard", **parameters):
        if estimator not in {"ard", "bayesian_ridge", "ridge"}:
            raise ValueError("unknown Bayesian/regression estimator")
        self.target_column, self.kind, self.parameters = (
            target_column,
            estimator,
            parameters,
        )

    def fit(self, x, y=None):
        from sklearn.linear_model import ARDRegression, BayesianRidge, Ridge

        a = matrix(x, minimum_rows=3)
        self.target = self.target_column % a.shape[1]
        if a.shape[1] < 2:
            raise ValueError("regression needs a target and at least one predictor")
        self.inputs = [i for i in range(a.shape[1]) if i != self.target]
        cls = {"ard": ARDRegression, "bayesian_ridge": BayesianRidge, "ridge": Ridge}[
            self.kind
        ]
        self.model = cls(**self.parameters).fit(a[:, self.inputs], a[:, self.target])
        residual = a[:, self.target] - self.model.predict(a[:, self.inputs])
        self.scale = max(float(np.std(residual)), 1e-6)
        return self

    def score_samples(self, x):
        a = matrix(x)
        return (
            np.abs(a[:, self.target] - self.model.predict(a[:, self.inputs]))
            / self.scale
        )


PYOD_MODELS = {
    "ecod": ("ecod", "ECOD"),
    "copod": ("copod", "COPOD"),
    "hbos": ("hbos", "HBOS"),
    "abod": ("abod", "ABOD"),
    "loda": ("loda", "LODA"),
    "sod": ("sod", "SOD"),
    "sos": ("sos", "SOS"),
    "loci": ("loci", "LOCI"),
    "cblof": ("cblof", "CBLOF"),
    "feature_bagging": ("feature_bagging", "FeatureBagging"),
    "pca_pyod": ("pca", "PCA"),
    "rod": ("rod", "ROD"),
    "inne": ("inne", "INNE"),
}


def pyod_detector(name, **parameters):
    module, cls = PYOD_MODELS[name]
    try:
        implementation = getattr(importlib.import_module("pyod.models." + module), cls)
    except ImportError as e:
        raise ImportError(
            "Install process-monitoring-toolkit[pyod] and the selected upstream model's dependencies"
        ) from e
    scoring = (
        "pyod_querywise"
        if name in {"ecod", "copod"}
        else "pyod_reference"
        if name in {"sod", "sos", "loci", "rod"}
        else "pyod"
    )
    return EstimatorDetector(implementation(**parameters), scoring=scoring)


def sklearn_detector(name, **parameters):
    from sklearn import ensemble, svm, neighbors, cluster, mixture, tree, neural_network

    choices = {
        "isolation_forest": (
            ensemble.IsolationForest,
            "negative_score",
            {"random_state": 0},
        ),
        "one_class_svm": (svm.OneClassSVM, "negative_score", {}),
        "lof": (neighbors.LocalOutlierFactor, "negative_score", {"novelty": True}),
        "knn_distance": (neighbors.NearestNeighbors, "distance", {"n_neighbors": 5}),
        "kmeans": (
            cluster.KMeans,
            "cluster",
            {"n_clusters": 3, "random_state": 0, "n_init": 10},
        ),
        "gmm": (
            mixture.GaussianMixture,
            "negative_score",
            {"n_components": 2, "random_state": 0},
        ),
        "random_forest": (
            ensemble.RandomForestClassifier,
            "classifier",
            {"n_estimators": 100, "random_state": 0, "class_weight": "balanced"},
        ),
        "extra_trees": (
            ensemble.ExtraTreesClassifier,
            "classifier",
            {"n_estimators": 100, "random_state": 0, "class_weight": "balanced"},
        ),
        "decision_tree": (
            tree.DecisionTreeClassifier,
            "classifier",
            {"random_state": 0, "class_weight": "balanced"},
        ),
        "svc": (svm.SVC, "classifier", {"random_state": 0, "class_weight": "balanced"}),
        "knn_classifier": (neighbors.KNeighborsClassifier, "classifier", {}),
        "mlp_classifier": (
            neural_network.MLPClassifier,
            "classifier",
            {"hidden_layer_sizes": (32,), "max_iter": 300, "random_state": 0},
        ),
        "hist_gradient_boosting": (
            ensemble.HistGradientBoostingClassifier,
            "classifier",
            {"random_state": 0},
        ),
    }
    cls, scoring, defaults = choices[name]
    normal_label = parameters.pop("normal_label", 0)
    defaults.update(parameters)
    if name == "svc":
        from sklearn.calibration import CalibratedClassifierCV

        if "probability" in defaults:
            raise ValueError("use calibration_cv rather than SVC probability fitting")
        cv = defaults.pop("calibration_cv", 3)
        return EstimatorDetector(
            CalibratedClassifierCV(svm.SVC(**defaults), cv=cv, ensemble=False),
            scoring="classifier",
            normal_label=normal_label,
        )
    if name == "lof" and not defaults.get("novelty"):
        raise ValueError("LOF must use novelty=True to score unseen observations")
    return EstimatorDetector(
        cls(**defaults), scoring=scoring, normal_label=normal_label
    )
