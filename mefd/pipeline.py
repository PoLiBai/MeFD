"""Baseline and enhanced NC/OH/DC classification pipelines."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import ClassifierMixin

from .data import to_coarse_labels
from .features import augment_relative_features
from .models import make_classifier


def _numeric_X(X: ArrayLike) -> NDArray[np.float64]:
    matrix = np.asarray(X, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != 5 or matrix.shape[0] == 0:
        raise ValueError(f"X must have shape (n, 5), got {matrix.shape}")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("X must contain finite, non-negative concentrations")
    return np.ascontiguousarray(matrix)


def _fine_y(y: ArrayLike, n_samples: int) -> NDArray[np.int64]:
    labels = np.asarray(y)
    if labels.ndim != 1 or labels.shape[0] != n_samples:
        raise ValueError(f"y must have shape ({n_samples},), got {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("y must have integer dtype")
    labels = labels.astype(np.int64, copy=False)
    if not np.isin(labels, np.arange(7)).all():
        raise ValueError("Fine labels must lie in 0..6")
    return labels


class FlatSevenClassifier:
    """Train on the seven source labels and map predictions to NC/OH/DC."""

    def __init__(self, algorithm: str, seed: int) -> None:
        self.algorithm = algorithm.upper()
        self.seed = int(seed)

    def fit(self, X: ArrayLike, y_fine: ArrayLike) -> "FlatSevenClassifier":
        features = _numeric_X(X)
        labels = _fine_y(y_fine, features.shape[0])
        self.model_: ClassifierMixin = make_classifier(
            self.algorithm, self.seed, profile="baseline"
        )
        self.model_.fit(features, labels)
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        if not hasattr(self, "model_"):
            raise RuntimeError("Call fit before predict")
        fine = np.asarray(self.model_.predict(_numeric_X(X)), dtype=np.int64)
        if not np.isin(fine, np.arange(7)).all():
            raise RuntimeError("Classifier returned a label outside 0..6")
        return to_coarse_labels(fine)


class MeFDClassifier:
    """Predict NC/OH/DC from raw gases plus ten clipped ratio features."""

    def __init__(self, algorithm: str, seed: int) -> None:
        self.algorithm = algorithm.upper()
        self.seed = int(seed)

    def fit(self, X: ArrayLike, y_fine: ArrayLike) -> "MeFDClassifier":
        features = _numeric_X(X)
        labels = _fine_y(y_fine, features.shape[0])
        self.model_: ClassifierMixin = make_classifier(
            self.algorithm, self.seed, profile="mefd"
        )
        self.model_.fit(
            augment_relative_features(features),
            to_coarse_labels(labels),
        )
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.int64]:
        if not hasattr(self, "model_"):
            raise RuntimeError("Call fit before predict")
        features = _numeric_X(X)
        coarse = np.asarray(
            self.model_.predict(augment_relative_features(features)),
            dtype=np.int64,
        )
        if not np.isin(coarse, (0, 1, 2)).all():
            raise RuntimeError("Classifier returned a label outside 0..2")
        return coarse


__all__ = ["FlatSevenClassifier", "MeFDClassifier"]
