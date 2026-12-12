from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
from json import dumps
from math import fsum, log
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import fmin_l_bfgs_b  # type: ignore[import-untyped]
from scipy.special import expit  # type: ignore[import-untyped]

type Method = Literal["platt", "temperature", "beta", "isotonic"]
type LabelSource = Literal["synthetic", "hyperliquid_proxy"]
type Failure = Literal[
    "empty_block", "overlapping_blocks", "label_source_mismatch", "insufficient_step_samples", "fit_failed"
]
type FloatArray = NDArray[np.float64]

_RIDGE = 1e-4
_LOG_LOSS_EPSILON = 1e-6
_MIN_PROBABILITY = np.nextafter(0.0, 1.0)
_MAX_PROBABILITY = np.nextafter(1.0, 0.0)


@dataclass(frozen=True)
class CalibrationDeclaration:
    method: Method
    label_source: LabelSource
    test_start_ms: int
    minimum_step_samples: int | None = None

    def __post_init__(self) -> None:
        if self.method not in ("platt", "temperature", "beta", "isotonic"):
            raise ValueError("expected Platt, temperature, beta or isotonic calibration")
        if self.label_source not in ("synthetic", "hyperliquid_proxy"):
            raise ValueError("expected synthetic or explicitly proxy-labelled data")
        if type(self.test_start_ms) is not int or self.test_start_ms <= 0:
            raise ValueError("expected a positive test start time in milliseconds")
        if self.method == "isotonic":
            if type(self.minimum_step_samples) is not int or self.minimum_step_samples < 100:
                raise ValueError("expected at least 100 samples per isotonic step")
        elif self.minimum_step_samples is not None:
            raise ValueError("minimum step samples apply only to isotonic calibration")

    @property
    def sha256(self) -> str:
        payload = dumps(
            ("batch_calibration_v1", self.method, self.label_source, self.test_start_ms, self.minimum_step_samples)
        )
        return sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class Observation:
    probability: float
    outcome: int
    forecast_at_ms: int
    settled_at_ms: int
    label_source: LabelSource

    def __post_init__(self) -> None:
        if type(self.probability) is not float or not 0 < self.probability < 1:
            raise ValueError("expected a float probability strictly between 0 and 1")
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
class Scores:
    brier: float
    log_loss: float


@dataclass(frozen=True)
class CalibrationReport:
    label_source: LabelSource
    predictions: tuple[float, ...]
    raw: Scores
    calibrated: Scores
    logit_slope_at_half: float | None
    logit_intercept_at_half: float | None
    float_fields: ClassVar[tuple[str, ...]] = (
        "predictions",
        "raw.brier",
        "raw.log_loss",
        "calibrated.brier",
        "calibrated.log_loss",
        "logit_slope_at_half",
        "logit_intercept_at_half",
    )


@dataclass(frozen=True)
class CalibrationTrial:
    declaration_sha256: str
    report: CalibrationReport | None
    failure: Failure | None


@dataclass(frozen=True)
class _Fit:
    predict: Callable[[FloatArray], FloatArray]
    slope: float | None
    intercept: float | None


def _features(probabilities: FloatArray, method: Method) -> FloatArray:
    log_p = np.log(probabilities)
    neg_log_complement = -np.log1p(-probabilities)
    if method == "temperature":
        return (log_p + neg_log_complement)[:, None]
    ones = np.ones_like(probabilities)
    if method == "beta":
        return np.column_stack((log_p, neg_log_complement, ones))
    return np.column_stack((log_p + neg_log_complement, ones))


def _fit_logistic(rows: tuple[Observation, ...], method: Method) -> _Fit | None:
    features = _features(np.array([row.probability for row in rows]), method)
    outcomes = np.array([row.outcome for row in rows])
    identity = np.array({"platt": (1.0, 0.0), "temperature": (1.0,), "beta": (1.0, 1.0, 0.0)}[method])
    bounds = [(0.0, None)] * (len(identity) - 1) + [(None, None)]
    if method == "temperature":
        bounds = [(1e-8, None)]

    def objective(parameters: FloatArray) -> tuple[float, FloatArray]:
        logits = features @ parameters
        shift = parameters - identity
        signed_logits = np.where(outcomes == 1, -logits, logits)
        loss = np.logaddexp(0.0, signed_logits).mean() + _RIDGE * (shift @ shift) / 2
        residual = np.where(outcomes == 1, -expit(-logits), expit(logits))
        gradient = features.T @ residual / len(rows) + _RIDGE * shift
        return float(loss), gradient

    parameters, _, status = fmin_l_bfgs_b(objective, identity, bounds=bounds, pgtol=1e-9, factr=10)
    if status["warnflag"] != 0 or not np.isfinite(parameters).all():
        return None

    def predict(probabilities: FloatArray) -> FloatArray:
        return np.asarray(expit(_features(probabilities, method) @ parameters), dtype=np.float64)

    if method == "beta":
        a, b, c = map(float, parameters)
        return _Fit(predict, (a + b) / 2, c + (b - a) * log(2))
    intercept = 0.0 if method == "temperature" else float(parameters[1])
    return _Fit(predict, float(parameters[0]), intercept)


def fit_platt(rows: tuple[Observation, ...]) -> tuple[FloatArray, FloatArray] | None:
    if not rows:
        raise ValueError("expected at least one resolved observation")
    fit = _fit_logistic(rows, "platt")
    if fit is None or fit.slope is None or fit.intercept is None:
        return None
    coefficients = np.array([fit.slope, fit.intercept])
    features = _features(np.array([row.probability for row in rows]), "platt")
    logits = features @ coefficients
    weights = expit(logits) * expit(-logits)
    information = (features.T * weights) @ features / len(rows) + _RIDGE * np.eye(2)
    return coefficients, information


@dataclass(frozen=True)
class _Step:
    maximum: float
    positives: int
    count: int

    @property
    def rate(self) -> float:
        return self.positives / self.count


def _fit_isotonic(rows: tuple[Observation, ...], minimum_step_samples: int) -> _Fit | None:
    steps: list[_Step] = []

    def probability(row: Observation) -> float:
        return row.probability

    for value, tied_rows in groupby(sorted(rows, key=probability), key=probability):
        outcomes = [row.outcome for row in tied_rows]
        step = _Step(value, sum(outcomes), len(outcomes))
        while steps and steps[-1].positives * step.count >= step.positives * steps[-1].count:
            left = steps.pop()
            step = _Step(value, left.positives + step.positives, left.count + step.count)
        steps.append(step)

    if any(step.count < minimum_step_samples for step in steps):
        return None

    maxima = tuple(step.maximum for step in steps)

    def predict(probabilities: FloatArray) -> FloatArray:
        return np.array([steps[min(bisect_left(maxima, value), len(steps) - 1)].rate for value in probabilities])

    return _Fit(predict, None, None)


def _score(probabilities: tuple[float, ...], rows: tuple[Observation, ...]) -> Scores:
    pairs = tuple(zip(probabilities, (row.outcome for row in rows), strict=True))
    return Scores(
        fsum((p - y) ** 2 for p, y in pairs) / len(rows),
        -fsum(log(max(p, _LOG_LOSS_EPSILON)) if y else log(max(1 - p, _LOG_LOSS_EPSILON)) for p, y in pairs)
        / len(rows),
    )


def evaluate(
    declaration: CalibrationDeclaration, earlier: tuple[Observation, ...], later: tuple[Observation, ...]
) -> CalibrationTrial:
    key = declaration.sha256
    if not earlier or not later:
        return CalibrationTrial(key, None, "empty_block")
    if (
        max(row.settled_at_ms for row in earlier) >= declaration.test_start_ms
        or min(row.forecast_at_ms for row in later) < declaration.test_start_ms
    ):
        return CalibrationTrial(key, None, "overlapping_blocks")
    if any(row.label_source != declaration.label_source for block in (earlier, later) for row in block):
        return CalibrationTrial(key, None, "label_source_mismatch")

    if declaration.minimum_step_samples is not None:
        fit = _fit_isotonic(earlier, declaration.minimum_step_samples)
        if fit is None:
            return CalibrationTrial(key, None, "insufficient_step_samples")
    else:
        fit = _fit_logistic(earlier, declaration.method)
        if fit is None:
            return CalibrationTrial(key, None, "fit_failed")

    raw = tuple(row.probability for row in later)
    predictions = tuple(map(float, np.clip(fit.predict(np.array(raw)), _MIN_PROBABILITY, _MAX_PROBABILITY)))
    report = CalibrationReport(
        declaration.label_source, predictions, _score(raw, later), _score(predictions, later), fit.slope, fit.intercept
    )
    return CalibrationTrial(key, report, None)
