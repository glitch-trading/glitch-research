from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from math import fsum, isfinite, log, log1p
from statistics import correlation
from typing import ClassVar, Literal

import numpy as np
from scipy.optimize import fmin_l_bfgs_b  # type: ignore[import-untyped]
from scipy.special import expit  # type: ignore[import-untyped]

from quant.calibration import FloatArray, LabelSource, Scores

type Method = Literal["equal_weight_logit", "extremizing"]
type Failure = Literal[
    "empty_holdout",
    "overlapping_blocks",
    "label_source_mismatch",
    "input_mismatch",
    "correlation_undefined",
    "correlation_exceeds_bound",
    "fit_failed",
]


@dataclass(frozen=True)
class Extremizing:
    max_abs_correlation: float
    ridge: float
    allow_correlated_inputs: bool

    def __post_init__(self) -> None:
        if type(self.max_abs_correlation) is not float or not 0 <= self.max_abs_correlation < 1:
            raise ValueError("expected a float correlation bound in [0, 1)")
        if type(self.ridge) is not float or not isfinite(self.ridge) or self.ridge <= 0:
            raise ValueError("expected a positive finite float shrinkage penalty")
        if type(self.allow_correlated_inputs) is not bool:
            raise ValueError("expected a boolean correlation override")


@dataclass(frozen=True)
class PoolingDeclaration:
    inputs: tuple[str, ...]
    label_source: LabelSource
    test_start_ms: int
    extremizing: Extremizing | None

    def __post_init__(self) -> None:
        if (
            type(self.inputs) is not tuple
            or len(self.inputs) < 2
            or any(type(name) is not str or not name.strip() for name in self.inputs)
            or len(set(self.inputs)) != len(self.inputs)
        ):
            raise ValueError("expected a frozen tuple of at least two unique input names")
        if self.label_source not in ("synthetic", "hyperliquid_proxy"):
            raise ValueError("expected synthetic or explicitly proxy-labelled data")
        if type(self.test_start_ms) is not int or self.test_start_ms <= 0:
            raise ValueError("expected a positive holdout start time in milliseconds")
        if self.extremizing is not None and type(self.extremizing) is not Extremizing:
            raise ValueError("expected an extremizing declaration or None")


@dataclass(frozen=True)
class PoolingObservation:
    forecasts: tuple[tuple[str, float], ...]
    outcome: int
    forecast_at_ms: int
    settled_at_ms: int
    label_source: LabelSource

    def __post_init__(self) -> None:
        if type(self.forecasts) is not tuple or any(
            type(pair) is not tuple
            or len(pair) != 2
            or type(pair[0]) is not str
            or type(pair[1]) is not float
            or not 0 < pair[1] < 1
            for pair in self.forecasts
        ):
            raise ValueError("expected a frozen tuple of named float probabilities strictly between 0 and 1")
        if type(self.outcome) is not int or self.outcome not in (0, 1):
            raise ValueError("expected a binary integer outcome")
        if (
            type(self.forecast_at_ms) is not int
            or type(self.settled_at_ms) is not int
            or not 0 <= self.forecast_at_ms < self.settled_at_ms
        ):
            raise ValueError("expected nonnegative forecast time followed by settlement in milliseconds")
        if self.label_source not in ("synthetic", "hyperliquid_proxy"):
            raise ValueError("expected synthetic or explicitly proxy-labelled data")


@dataclass(frozen=True)
class PoolingTrial:
    method: Method
    failure: Failure | None
    predictions: tuple[float, ...] = ()
    scores: Scores | None = None
    multiplier: float | None = None
    max_abs_correlation: float | None = None


@dataclass(frozen=True)
class PoolingReport:
    declaration: PoolingDeclaration
    trials: tuple[PoolingTrial, ...]
    component_scores: tuple[tuple[str, Scores], ...]
    evidence: Literal["exploratory"] = field(default="exploratory", init=False)

    float_fields: ClassVar[tuple[str, ...]] = (
        "declaration.extremizing.max_abs_correlation",
        "declaration.extremizing.ridge",
        "trials[].predictions",
        "trials[].scores.brier",
        "trials[].scores.log_loss",
        "trials[].multiplier",
        "trials[].max_abs_correlation",
        "component_scores[].brier",
        "component_scores[].log_loss",
    )


def _validate_blocks(
    declaration: PoolingDeclaration, earlier: tuple[PoolingObservation, ...], later: tuple[PoolingObservation, ...]
) -> Failure | None:
    if not later:
        return "empty_holdout"
    if any(row.settled_at_ms >= declaration.test_start_ms for row in earlier) or any(
        row.forecast_at_ms < declaration.test_start_ms for row in later
    ):
        return "overlapping_blocks"
    rows = earlier + later
    if any(row.label_source != declaration.label_source for row in rows):
        return "label_source_mismatch"
    if any(tuple(name for name, _ in row.forecasts) != declaration.inputs for row in rows):
        return "input_mismatch"
    return None


def _logits(rows: tuple[PoolingObservation, ...]) -> FloatArray:
    return np.array([[log(p) - log1p(-p) for _, p in row.forecasts] for row in rows], dtype=np.float64)


def _score(probabilities: tuple[float, ...], rows: tuple[PoolingObservation, ...]) -> Scores:
    pairs = tuple(zip(probabilities, (row.outcome for row in rows), strict=True))
    return Scores(
        fsum((p - y) ** 2 for p, y in pairs) / len(rows),
        -fsum(log(p) if y else log1p(-p) for p, y in pairs) / len(rows),
    )


def _predict(logits: FloatArray) -> tuple[float, ...]:
    return tuple(map(float, np.clip(expit(logits), np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))))


def _extremize(
    config: Extremizing,
    earlier: tuple[PoolingObservation, ...],
    later: tuple[PoolingObservation, ...],
    later_logits: FloatArray,
) -> PoolingTrial:
    if len(earlier) < 2:
        return PoolingTrial("extremizing", "correlation_undefined")
    fit_logits = _logits(earlier)
    columns = tuple(tuple(map(float, column)) for column in fit_logits.T)
    if any(min(column) == max(column) for column in columns):
        return PoolingTrial("extremizing", "correlation_undefined")
    max_correlation = min(1.0, max(abs(correlation(left, right)) for left, right in combinations(columns, 2)))
    if max_correlation > config.max_abs_correlation and not config.allow_correlated_inputs:
        return PoolingTrial("extremizing", "correlation_exceeds_bound", max_abs_correlation=max_correlation)

    margins = fit_logits.mean(axis=1) * np.array([1 - 2 * row.outcome for row in earlier])

    def objective(parameters: FloatArray) -> tuple[float, FloatArray]:
        shift = float(parameters[0]) - 1
        signed_logits = parameters[0] * margins
        penalty_gradient = config.ridge * shift
        loss = np.logaddexp(0.0, signed_logits).mean() + penalty_gradient * (shift / 2)
        gradient = np.mean(margins * expit(signed_logits)) + penalty_gradient
        return float(loss), np.array([gradient])

    parameters, _, status = fmin_l_bfgs_b(objective, np.array([1.0]), bounds=[(1.0, None)], pgtol=1e-9, factr=10)
    multiplier = float(parameters[0])
    if status["warnflag"] != 0 or not isfinite(multiplier):
        return PoolingTrial("extremizing", "fit_failed", max_abs_correlation=max_correlation)
    predictions = _predict(multiplier * later_logits)
    return PoolingTrial("extremizing", None, predictions, _score(predictions, later), multiplier, max_correlation)


def evaluate(
    declaration: PoolingDeclaration, earlier: tuple[PoolingObservation, ...], later: tuple[PoolingObservation, ...]
) -> PoolingReport:
    failure = _validate_blocks(declaration, earlier, later)
    if failure is not None:
        methods: tuple[Method, ...] = (
            ("equal_weight_logit",) if declaration.extremizing is None else ("equal_weight_logit", "extremizing")
        )
        return PoolingReport(declaration, tuple(PoolingTrial(method, failure) for method in methods), ())

    logits = _logits(later).mean(axis=1)
    predictions = _predict(logits)
    trials: tuple[PoolingTrial, ...] = (
        PoolingTrial("equal_weight_logit", None, predictions, _score(predictions, later)),
    )
    if declaration.extremizing is not None:
        trials += (_extremize(declaration.extremizing, earlier, later, logits),)
    component_scores = tuple(
        (name, _score(tuple(row.forecasts[index][1] for row in later), later))
        for index, name in enumerate(declaration.inputs)
    )
    return PoolingReport(declaration, trials, component_scores)
