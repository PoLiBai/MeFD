"""Deterministic classifier factories used by the release runner."""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

from sklearn.base import ClassifierMixin
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


ALGORITHMS: Final[tuple[str, ...]] = ("DT", "LR", "NB", "SV", "RF", "AB")


def make_classifier(
    name: str,
    seed: int,
    *,
    profile: str = "baseline",
) -> ClassifierMixin:
    """Create one classifier for raw (baseline) or enhanced features."""

    normalized = name.upper()
    if profile not in {"baseline", "mefd"}:
        raise ValueError("profile must be 'baseline' or 'mefd'")

    def logistic() -> ClassifierMixin:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=3.0,
                        solver="lbfgs",
                        max_iter=2_000,
                        random_state=seed,
                    ),
                ),
            ]
        )

    svm = (
        (lambda: SVC(C=1_000.0, kernel="rbf", gamma="scale"))
        if profile == "baseline"
        else (
            lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", SVC(C=1_000.0, kernel="rbf", gamma="scale")),
                ]
            )
        )
    )
    factories: dict[str, Callable[[], ClassifierMixin]] = {
        "DT": lambda: DecisionTreeClassifier(random_state=seed),
        "LR": logistic,
        "NB": GaussianNB,
        "SV": svm,
        "RF": lambda: RandomForestClassifier(random_state=seed, n_jobs=1),
        "AB": lambda: AdaBoostClassifier(random_state=seed),
    }
    try:
        return factories[normalized]()
    except KeyError as exc:
        choices = ", ".join(ALGORITHMS)
        raise ValueError(f"Unknown algorithm {name!r}; choose one of {choices}") from exc


__all__ = ["ALGORITHMS", "make_classifier"]
