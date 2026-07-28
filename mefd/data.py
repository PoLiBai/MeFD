"""Secure loading and label semantics for the numeric DGA dataset."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from os import PathLike
from pathlib import Path
from typing import Final

import numpy as np
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray


EXPECTED_DGA_SHA256: Final[str] = (
    "d2065e648a7c71198e900c4813310689e4e4fdbeb1628a10dc6ce632a8eef792"
)
EXPECTED_X_SHAPE: Final[tuple[int, int]] = (2910, 5)
EXPECTED_Y_SHAPE: Final[tuple[int]] = (2910,)
EXPECTED_FINE_LABEL_COUNTS: Final[tuple[int, ...]] = (
    740,
    229,
    193,
    662,
    232,
    396,
    458,
)

DEFAULT_DATA_PATH: Final[Path] = Path(__file__).resolve().parent.parent / "DGA_data.npz"

FEATURE_NAMES: Final[tuple[str, ...]] = ("H2", "CH4", "C2H6", "C2H4", "C2H2")
COARSE_LABEL_NAMES: Final[tuple[str, ...]] = ("NC", "OH", "DC")

# Fine labels: 0=NC, 1/2/3=OH states, 4/5/6=DC states.
FINE_TO_COARSE: NDArray[np.int64] = np.asarray([0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
FINE_TO_COARSE.setflags(write=False)


class DataValidationError(ValueError):
    """Raised when the DGA file does not match its fixed data contract."""


def load_dga_data(
    path: str | PathLike[str] = DEFAULT_DATA_PATH,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Load the verified numeric NPZ dataset as ``(X, y_fine)``.

    The archive must match the fixed SHA-256 digest and contain exactly two
    non-object arrays: ``X`` as float64 with shape ``(2910, 5)`` and ``y`` as
    int64 with shape ``(2910,)``.
    """

    data_path = Path(path)
    blob = data_path.read_bytes()
    actual_digest = sha256(blob).hexdigest()
    if actual_digest != EXPECTED_DGA_SHA256:
        raise DataValidationError(
            f"SHA-256 mismatch for {data_path}: expected {EXPECTED_DGA_SHA256}, "
            f"got {actual_digest}"
        )

    try:
        loaded = np.load(BytesIO(blob), allow_pickle=False)
        if not isinstance(loaded, NpzFile):
            raise DataValidationError("Expected an NPZ archive")
        with loaded as archive:
            if len(archive.files) != 2 or set(archive.files) != {"X", "y"}:
                raise DataValidationError(
                    f"Expected archive keys ['X', 'y'], got {sorted(archive.files)}"
                )
            X = archive["X"]
            y_fine = archive["y"]
    except DataValidationError:
        raise
    except Exception as exc:  # pragma: no cover - exact backend exception varies
        raise DataValidationError(f"Could not load the numeric NPZ archive: {exc}") from exc

    if X.shape != EXPECTED_X_SHAPE:
        raise DataValidationError(f"Expected X shape {EXPECTED_X_SHAPE}, got {X.shape}")
    if y_fine.shape != EXPECTED_Y_SHAPE:
        raise DataValidationError(f"Expected y shape {EXPECTED_Y_SHAPE}, got {y_fine.shape}")
    if X.dtype != np.dtype(np.float64):
        raise DataValidationError(f"Expected X dtype float64, got {X.dtype}")
    if y_fine.dtype != np.dtype(np.int64):
        raise DataValidationError(f"Expected y dtype int64, got {y_fine.dtype}")
    if not np.isfinite(X).all():
        raise DataValidationError("Feature matrix contains NaN or infinity")
    if (X < 0).any():
        raise DataValidationError("Gas concentrations must be non-negative")
    if not np.isin(y_fine, np.arange(7, dtype=np.int64)).all():
        raise DataValidationError("Fine labels must lie in 0..6")

    counts = tuple(np.bincount(y_fine, minlength=7).tolist())
    if counts != EXPECTED_FINE_LABEL_COUNTS:
        raise DataValidationError(
            f"Expected fine-label counts {EXPECTED_FINE_LABEL_COUNTS}, got {counts}"
        )

    return np.ascontiguousarray(X), np.ascontiguousarray(y_fine)


def to_coarse_labels(y_fine: NDArray[np.integer] | list[int]) -> NDArray[np.int64]:
    """Map fine labels 0..6 to ``0=NC, 1=OH, 2=DC``."""

    labels = _coerce_fine_labels(y_fine)
    return FINE_TO_COARSE[labels]


def _coerce_fine_labels(y_fine: NDArray[np.integer] | list[int]) -> NDArray[np.int64]:
    labels = np.asarray(y_fine)
    if labels.ndim != 1:
        raise ValueError(f"Fine labels must be one-dimensional, got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Fine labels must have integer dtype")
    labels = labels.astype(np.int64, copy=False)
    if not np.isin(labels, np.arange(7, dtype=np.int64)).all():
        raise ValueError("Fine labels must lie in 0..6")
    return labels


__all__ = [
    "COARSE_LABEL_NAMES",
    "DEFAULT_DATA_PATH",
    "DataValidationError",
    "EXPECTED_DGA_SHA256",
    "EXPECTED_FINE_LABEL_COUNTS",
    "EXPECTED_X_SHAPE",
    "EXPECTED_Y_SHAPE",
    "FEATURE_NAMES",
    "FINE_TO_COARSE",
    "load_dga_data",
    "to_coarse_labels",
]
