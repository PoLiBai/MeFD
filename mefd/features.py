"""Fixed relative-ratio features used by the classification experiment."""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .data import FEATURE_NAMES


RI_PAIRS: Final[tuple[tuple[int, int], ...]] = tuple(
    (numerator, denominator)
    for numerator in range(len(FEATURE_NAMES))
    for denominator in range(numerator + 1, len(FEATURE_NAMES))
)
RATIO_CLIP_LIMIT: Final[float] = 10.0


def _validate_features(X: ArrayLike) -> NDArray[np.float64]:
    features = np.asarray(X, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"X must have shape (n, {len(FEATURE_NAMES)}), got {features.shape}")
    if features.shape[0] == 0:
        raise ValueError("X must contain at least one sample")
    if not np.isfinite(features).all():
        raise ValueError("X contains NaN or infinity")
    if (features < 0).any():
        raise ValueError("Gas concentrations must be non-negative")
    return np.ascontiguousarray(features)


def _safe_clipped_divide(
    numerator: NDArray[np.float64],
    denominator: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Divide non-negative arrays with deterministic zero handling.

    ``0/0`` is defined as zero.  A positive numerator divided by zero is
    defined as the fixed clipping limit. All other ratios are clipped to the
    same range.
    NumPy broadcasting between numerator and denominator is supported.
    """

    output_shape = np.broadcast_shapes(numerator.shape, denominator.shape)
    output = np.zeros(output_shape, dtype=np.float64)
    np.divide(numerator, denominator, out=output, where=denominator != 0)
    output = np.where(
        (denominator == 0) & (numerator > 0), RATIO_CLIP_LIMIT, output
    )
    np.clip(output, 0.0, RATIO_CLIP_LIMIT, out=output)
    return output


def relative_importance_features(X: ArrayLike) -> NDArray[np.float64]:
    """Return ten pairwise ``x_i/x_j`` features in a fixed order."""

    features = _validate_features(X)
    ratios = np.empty((features.shape[0], len(RI_PAIRS)), dtype=np.float64)
    for column, (numerator, denominator) in enumerate(RI_PAIRS):
        ratios[:, column] = _safe_clipped_divide(
            features[:, numerator], features[:, denominator]
        )
    return ratios


def augment_relative_features(X: ArrayLike) -> NDArray[np.float64]:
    """Concatenate the five raw concentrations and ten RI features."""

    features = _validate_features(X)
    return np.concatenate((features, relative_importance_features(features)), axis=1)


__all__ = [
    "RI_PAIRS",
    "RATIO_CLIP_LIMIT",
    "augment_relative_features",
    "relative_importance_features",
]
