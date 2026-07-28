#!/usr/bin/env python3
"""Reproduce the fixed NC/OH/DC macro classification table."""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from mefd.data import load_dga_data, to_coarse_labels
from mefd.metrics import compute_macro_metrics
from mefd.models import ALGORITHMS
from mefd.pipeline import FlatSevenClassifier, MeFDClassifier


RATIOS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SEEDS = tuple(range(10))
METHODS = ("baseline", "mefd")
OUTPUT_FILENAME = "classification_table.csv"


def run_one_split(
    X: np.ndarray,
    y_fine: np.ndarray,
    train_ratio: float,
    seed: int,
    algorithm: str,
) -> list[dict[str, float | str]]:
    """Return baseline and MeFD macro metrics for one deterministic split."""

    train_idx, test_idx = train_test_split(
        np.arange(y_fine.size),
        train_size=float(train_ratio),
        random_state=int(seed),
    )
    predictions = {
        "baseline": FlatSevenClassifier(algorithm, seed)
        .fit(X[train_idx], y_fine[train_idx])
        .predict(X[test_idx]),
        "mefd": MeFDClassifier(algorithm, seed)
        .fit(X[train_idx], y_fine[train_idx])
        .predict(X[test_idx]),
    }
    truth = to_coarse_labels(y_fine[test_idx])
    return [
        {
            "algorithm": algorithm,
            "method": method,
            **compute_macro_metrics(truth, prediction),
        }
        for method, prediction in predictions.items()
    ]


def build_classification_table(
    records: list[dict[str, float | str]],
    *,
    expected_count: int | None = None,
) -> list[dict[str, str]]:
    """Aggregate runs with population standard deviation and table formatting."""

    grouped: dict[tuple[str, str], dict[str, list[float]]] = {
        (algorithm, method): {"precision": [], "recall": []}
        for algorithm in ALGORITHMS
        for method in METHODS
    }
    for record in records:
        key = (str(record["algorithm"]), str(record["method"]))
        if key not in grouped:
            raise ValueError(f"Unexpected algorithm/method pair: {key}")
        for metric in ("precision", "recall"):
            value = float(record[metric])
            if not np.isfinite(value):
                raise ValueError(f"Non-finite {metric} for {key}")
            grouped[key][metric].append(value)

    rows: list[dict[str, str]] = []
    for algorithm in ALGORITHMS:
        for method in METHODS:
            values = grouped[(algorithm, method)]
            count = len(values["precision"])
            if count == 0 or len(values["recall"]) != count:
                raise ValueError(f"Missing or incomplete records for {(algorithm, method)}")
            if expected_count is not None and count != expected_count:
                raise ValueError(
                    f"Expected {expected_count} records for {(algorithm, method)}, got {count}"
                )

            def formatted(metric: str) -> str:
                samples = np.asarray(values[metric], dtype=np.float64)
                return f"{np.mean(samples):.3f} ± {np.std(samples, ddof=0):.3f}"

            rows.append(
                {
                    "Algorithm": algorithm if method == "baseline" else f"MeFD·{algorithm}",
                    "Precision": formatted("precision"),
                    "Recall": formatted("recall"),
                }
            )
    return rows


def _prepare_output_directory(output: Path) -> Path:
    """Accept a new/empty directory or one containing only the prior table."""

    if output.exists():
        if not output.is_dir():
            raise SystemExit(f"Output path is not a directory: {output}")
        unexpected = sorted(
            entry.name for entry in output.iterdir() if entry.name != OUTPUT_FILENAME
        )
        if unexpected:
            raise SystemExit(
                f"Output directory contains unrelated files: {', '.join(unexpected)}"
            )
        existing_table = output / OUTPUT_FILENAME
        if existing_table.exists() and not existing_table.is_file():
            raise SystemExit(f"Output table path is not a file: {existing_table}")
    else:
        output.mkdir(parents=True)
    return output / OUTPUT_FILENAME


def _write_table_atomic(path: Path, rows: list[dict[str, str]]) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=("Algorithm", "Precision", "Recall"),
            )
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).with_name("results"),
        help="New/empty directory, or one containing only classification_table.csv",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_path = _prepare_output_directory(args.output)
    X, y_fine = load_dga_data()

    records: list[dict[str, float | str]] = []
    total = len(RATIOS) * len(SEEDS) * len(ALGORITHMS)
    completed = 0
    started = time.time()
    for ratio in RATIOS:
        for seed in SEEDS:
            for algorithm in ALGORITHMS:
                records.extend(run_one_split(X, y_fine, ratio, seed, algorithm))
                completed += 1
                if not args.quiet and (
                    completed == total or completed % max(1, total // 20) == 0
                ):
                    print(
                        f"[{completed:>4}/{total}] elapsed={time.time() - started:.1f}s",
                        flush=True,
                    )

    table = build_classification_table(
        records,
        expected_count=len(RATIOS) * len(SEEDS),
    )
    _write_table_atomic(output_path, table)

    if not args.quiet:
        print("\nAlgorithm,Precision,Recall")
        for row in table:
            print(f"{row['Algorithm']},{row['Precision']},{row['Recall']}")
        print(f"\nArtifact: {output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

