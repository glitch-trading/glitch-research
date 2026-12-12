from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from math import fsum, isfinite, log, log1p, nextafter
from typing import ClassVar, Literal

from scipy.optimize import brentq  # type: ignore[import-untyped]
from scipy.special import expit  # type: ignore[import-untyped]

from quant.bar_drift import BAR_DRIFT_TRIALS, BarTrial, VolumeBar, bar_drift
from quant.momentum_drift import MomentumConfig

type Failure = Literal["unavailable_label", "missing_outcome_class", "numeric_failure"]


@dataclass(frozen=True)
class BarLogisticDeclaration:
    ridge: Decimal
    trials: ClassVar[tuple[BarTrial, ...]] = BAR_DRIFT_TRIALS

    def __post_init__(self) -> None:
        if type(self.ridge) is not Decimal or not self.ridge.is_finite() or self.ridge <= 0:
            raise ValueError("expected a positive finite Decimal ridge penalty")
        if not 0 < float(self.ridge) < float("inf"):
            raise ValueError("expected a positive finite ridge penalty in binary64")


@dataclass(frozen=True)
class Forecast:
    config: MomentumConfig
    bars: tuple[VolumeBar, ...]
    baseline: Decimal

    def __post_init__(self) -> None:
        if type(self.baseline) is not Decimal or not self.baseline.is_finite() or not 0 < self.baseline < 1:
            raise ValueError("expected a finite Decimal baseline probability strictly between 0 and 1")
        if not 0 < float(self.baseline) < 1:
            raise ValueError("expected a baseline probability strictly between 0 and 1 in binary64")

    def baseline_logit(self) -> float:
        probability = float(self.baseline)
        return log(probability) - log1p(-probability)


@dataclass(frozen=True)
class SettledForecast:
    forecast: Forecast
    outcome: int
    label_available_ms: int

    def __post_init__(self) -> None:
        if type(self.outcome) is not int or self.outcome not in (0, 1):
            raise ValueError("expected a binary integer outcome")
        if type(self.label_available_ms) is not int or self.label_available_ms <= self.forecast.config.cutoff_ms:
            raise ValueError("expected label availability strictly after the forecast cutoff")


@dataclass(frozen=True)
class TrialScore:
    trial: BarTrial
    failure: Failure | None
    coefficient: Decimal | None = None
    probability: Decimal | None = None


@dataclass(frozen=True)
class BarLogisticReport:
    declaration: BarLogisticDeclaration
    target: MomentumConfig
    baseline: Decimal
    evidence: Literal["synthetic", "exploratory"]
    trials: tuple[TrialScore, ...]
    float_statistics: str = field(
        init=False,
        default="Ridge penalty, signed features, baseline probabilities, logits, fit gradients, "
        "coefficients and adjusted probabilities use binary64 during scoring.",
    )


def _float_feature(value: Fraction) -> float:
    encoded = float(value)
    if not isfinite(encoded) or (value and not encoded):
        raise ArithmeticError("feature outside the finite binary64 range")
    return encoded


def _decimal(value: float) -> Decimal:
    encoded = Decimal.from_float(value)
    if not encoded.is_finite() or float(encoded) != value:
        raise ArithmeticError("expected a finite exact binary64 round trip")
    return encoded


def _score_trial(
    trial: BarTrial,
    ridge: float,
    training: tuple[tuple[float, int, Fraction], ...],
    target_feature: Fraction,
    target: Forecast,
) -> TrialScore:
    try:
        feature = _float_feature(target_feature)
        margins = tuple((direction * logit, direction * _float_feature(x)) for logit, direction, x in training)
        count = len(margins)

        def gradient(coefficient: float) -> float:
            return ridge * coefficient - fsum(
                (x / count) * float(expit(-(logit + coefficient * x))) for logit, x in margins
            )

        coefficient = 0.0
        if gradient(0.0) < 0:
            bound = 2 * (fsum(abs(x) / count for _, x in margins) / ridge)
            if not isfinite(bound) or bound <= 0 or not isfinite(ridge * bound):
                raise ArithmeticError("expected a finite coefficient bracket")
            coefficient = float(brentq(gradient, 0.0, bound, xtol=nextafter(0.0, 1.0)))
            if coefficient <= 0:
                raise ArithmeticError("positive coefficient underflows binary64")

        offset = coefficient * feature
        if not isfinite(offset) or (coefficient and feature and not offset):
            raise ArithmeticError("target logit offset outside the finite binary64 range")
        probability = target.baseline
        if offset:
            adjusted = float(expit(target.baseline_logit() + offset))
            if not 0 < adjusted < 1:
                raise ArithmeticError("adjusted probability saturated in binary64")
            probability = _decimal(adjusted)
        return TrialScore(trial, None, _decimal(coefficient), probability)
    except (ArithmeticError, RuntimeError):
        return TrialScore(trial, "numeric_failure")


def score_bar_drift(
    declaration: BarLogisticDeclaration, training: tuple[SettledForecast, ...], target: Forecast
) -> BarLogisticReport:
    if any(
        (row.forecast.config.asset, row.forecast.config.source) != (target.config.asset, target.config.source)
        for row in training
    ):
        raise ValueError("expected a common asset and source for training and forecast")
    cutoffs = {row.forecast.config.cutoff_ms for row in training}
    if len(cutoffs) != len(training):
        raise ValueError("expected unique training cutoffs")
    target_features = bar_drift(target.config, target.bars).estimates
    evidence: Literal["synthetic", "exploratory"] = (
        "synthetic" if target.config.source == "synthetic" else "exploratory"
    )

    failure: Failure | None = None
    if any(row.label_available_ms >= target.config.cutoff_ms for row in training):
        failure = "unavailable_label"
    elif {row.outcome for row in training} != {0, 1}:
        failure = "missing_outcome_class"
    if failure is not None:
        return BarLogisticReport(
            declaration,
            target.config,
            target.baseline,
            evidence,
            tuple(TrialScore(trial, failure) for trial in declaration.trials),
        )

    features = tuple(bar_drift(row.forecast.config, row.forecast.bars).estimates for row in training)
    observations = tuple((row.forecast.baseline_logit(), 2 * row.outcome - 1) for row in training)
    scores = tuple(
        _score_trial(
            estimate.trial,
            float(declaration.ridge),
            tuple(
                (logit, direction, values[index].value)
                for (logit, direction), values in zip(observations, features, strict=True)
            ),
            estimate.value,
            target,
        )
        for index, estimate in enumerate(target_features)
    )
    return BarLogisticReport(declaration, target.config, target.baseline, evidence, scores)
