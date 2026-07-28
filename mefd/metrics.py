"""Macro precision and recall for NC/OH/DC classification."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _coarse_vector(values: ArrayLike, name: str) -> NDArray[np.int64]:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must have integer dtype")
    array = array.astype(np.int64, copy=False)
    if not np.isin(array, (0, 1, 2)).all():
        raise ValueError(f"{name} values must lie in (0, 1, 2)")
    return array


def compute_macro_metrics(
    y_true_coarse: ArrayLike,
    y_pred_coarse: ArrayLike,
) -> dict[str, float]:
    """Return unweighted macro precision and recall over NC, OH, and DC."""

    y_true = _coarse_vector(y_true_coarse, "y_true_coarse")
    y_pred = _coarse_vector(y_pred_coarse, "y_pred_coarse")
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Prediction shape {y_pred.shape} does not match truth {y_true.shape}")
    if y_true.size == 0:
        raise ValueError("Metrics require at least one sample")

    precision: list[float] = []
    recall: list[float] = []
    for label in (0, 1, 2):
        true_mask = y_true == label
        pred_mask = y_pred == label
        true_positive = int(np.sum(true_mask & pred_mask))
        predicted_positive = int(np.sum(pred_mask))
        actual_positive = int(np.sum(true_mask))
        class_precision = true_positive / predicted_positive if predicted_positive else 0.0
        class_recall = true_positive / actual_positive if actual_positive else 0.0
        precision.append(class_precision)
        recall.append(class_recall)
    return {
        "precision": float(np.mean(precision)),
        "recall": float(np.mean(recall)),
    }


__all__ = ["compute_macro_metrics"]
