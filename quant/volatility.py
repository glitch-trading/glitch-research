from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from math import erfc, isfinite, log, sqrt
from statistics import NormalDist, fmean
from typing import Literal

Asset = Literal["BTC", "ETH", "SOL"]
Estimator = Literal["trailing_rv", "ewma"]
PriceRole = Literal["synthetic", "settlement_proxy"]
Failure = Literal["no_scored_forecasts", "nonpositive_forecast", "nonfinite_loss"]
ESTIMATORS: tuple[Estimator, Estimator] = ("trailing_rv", "ewma")
WINDOW = 30
DECAY = 0.94
SECONDS = 60
MIN_PAIRED_ORIGINS = 30


def _validate_timestamp(timestamp: int) -> None:
    if type(timestamp) is not int or timestamp < 0 or timestamp % SECONDS:
        raise ValueError("expected a Unix timestamp in seconds on a minute boundary")


@dataclass(frozen=True)
class Close:
    timestamp: int
    price: Decimal

    def __post_init__(self) -> None:
        _validate_timestamp(self.timestamp)
        if not isinstance(self.price, Decimal) or not self.price.is_finite() or self.price <= 0:
            raise ValueError("expected a positive finite Decimal close")


@dataclass(frozen=True)
class Declaration:
    asset: Asset
    evaluation_start: int
    price_role: PriceRole
    estimators: tuple[Estimator, Estimator] = field(init=False, default=ESTIMATORS)
    trailing_minutes: int = field(init=False, default=WINDOW)
    ewma_decay: float = field(init=False, default=DECAY)

    def __post_init__(self) -> None:
        _validate_timestamp(self.evaluation_start)
        if self.asset not in ("BTC", "ETH", "SOL"):
            raise ValueError("expected asset BTC, ETH or SOL")
        if self.price_role not in ("synthetic", "settlement_proxy"):
            raise ValueError("expected price role synthetic or settlement_proxy")


@dataclass(frozen=True)
class Forecast:
    origin: Close
    trailing_rv: float
    ewma: float

    def variance(self, estimator: Estimator) -> float:
        if estimator == "trailing_rv":
            return self.trailing_rv
        if estimator == "ewma":
            return self.ewma
        raise ValueError("expected estimator trailing_rv or ewma")

    def sigma(self, estimator: Estimator) -> Decimal:
        relative_sigma = sqrt(self.variance(estimator)) / sqrt(SECONDS)
        try:
            price_sigma = float(Fraction(self.origin.price) * Fraction(relative_sigma))
        except OverflowError as error:
            raise ValueError("price sigma is outside the float range") from error
        if not isfinite(price_sigma) or (relative_sigma > 0 and price_sigma == 0):
            raise ValueError("price sigma is outside the float range")
        return Decimal.from_float(price_sigma)


@dataclass(frozen=True)
class Trial:
    estimator: Estimator
    qlike: float | None
    mse: float | None
    failure: Failure | None


@dataclass(frozen=True)
class Comparison:
    mean_difference: float
    interval_95: tuple[float, float] | None
    p_value: float | None


@dataclass(frozen=True)
class Report:
    declaration: Declaration
    trials: tuple[Trial, Trial]
    pairs: int
    qlike_comparison: Comparison | None
    mse_comparison: Comparison | None
    history: Literal["exploratory"] = field(init=False, default="exploratory")
    variance_units: str = field(init=False, default="squared simple return per minute")
    sigma_units: str = field(init=False, default="price units per square root second")
    float_values: str = field(
        init=False,
        default="squared returns, variances, decay, sigma before Decimal conversion, losses, paired statistics",
    )


def _squared_returns(closes: Sequence[Close]) -> tuple[float, ...]:
    squared_returns: list[float] = []
    for earlier, later in zip(closes, closes[1:]):
        if later.timestamp - earlier.timestamp != SECONDS:
            raise ValueError("expected contiguous, strictly increasing minute closes")
        exact_return = Fraction(later.price) / Fraction(earlier.price) - 1
        try:
            squared_return = float(exact_return**2)
        except OverflowError as error:
            raise ValueError("squared return is outside the float range") from error
        if exact_return and squared_return == 0:
            raise ValueError("squared return is outside the float range")
        squared_returns.append(squared_return)
    return tuple(squared_returns)


def _forecasts(closes: Sequence[Close], squared_returns: Sequence[float]) -> tuple[Forecast, ...]:
    result: list[Forecast] = []
    trailing: deque[float] = deque(maxlen=WINDOW)
    ewma = 0.0
    for close, squared_return in zip(closes[1:], squared_returns, strict=True):
        trailing.append(squared_return)
        if len(trailing) < WINDOW:
            continue
        trailing_rv = sum(value / WINDOW for value in trailing)
        ewma = DECAY * ewma + (1 - DECAY) * squared_return if result else trailing_rv
        result.append(Forecast(close, trailing_rv, ewma))
    return tuple(result)


def forecasts(closes: Sequence[Close]) -> tuple[Forecast, ...]:
    return _forecasts(closes, _squared_returns(closes))


def _score(estimator: Estimator, origins: Sequence[tuple[Forecast, float]]) -> tuple[Trial, list[float], list[float]]:
    if not origins:
        return Trial(estimator, None, None, "no_scored_forecasts"), [], []
    qlike: list[float] = []
    squared_errors: list[float] = []
    for forecast, target in origins:
        variance = forecast.variance(estimator)
        if variance <= 0:
            return Trial(estimator, None, None, "nonpositive_forecast"), [], []
        loss = log(variance) + target / variance
        error = target - variance
        squared_error = error * error
        if not isfinite(loss) or not isfinite(squared_error):
            return Trial(estimator, None, None, "nonfinite_loss"), [], []
        qlike.append(loss)
        squared_errors.append(squared_error)
    count = len(origins)
    return (
        Trial(estimator, sum(loss / count for loss in qlike), sum(error / count for error in squared_errors), None),
        qlike,
        squared_errors,
    )


def _compare(control: Sequence[float], candidate: Sequence[float]) -> Comparison:
    count = len(control)
    paired = [other - base for base, other in zip(control, candidate, strict=True)]
    scale = max(map(abs, paired))
    if scale == 0:
        return Comparison(0.0, None, None)
    differences = [difference / scale for difference in paired]
    average = fmean(differences)
    mean_difference = average * scale
    if count < MIN_PAIRED_ORIGINS:
        return Comparison(mean_difference, None, None)
    centered = [value - average for value in differences]
    bandwidth = int(count ** (1 / 3))
    variance = fmean(value * value for value in centered)
    for lag in range(1, bandwidth + 1):
        covariance = sum(a * b for a, b in zip(centered[lag:], centered)) / count
        variance += 2 * (1 - lag / (bandwidth + 1)) * covariance
    if variance <= 0:
        return Comparison(mean_difference, None, None)
    standard_error = sqrt(variance / count)
    margin = NormalDist().inv_cdf(0.975) * standard_error
    interval = ((average - margin) * scale, (average + margin) * scale)
    if not all(map(isfinite, interval)):
        return Comparison(mean_difference, None, None)
    return Comparison(mean_difference, interval, erfc(abs(average / standard_error) / sqrt(2)))


def benchmark(declaration: Declaration, closes: Sequence[Close]) -> Report:
    squared_returns = _squared_returns(closes)
    origins = [
        (forecast, target)
        for forecast, target in zip(_forecasts(closes, squared_returns)[:-1], squared_returns[WINDOW:], strict=True)
        if forecast.origin.timestamp >= declaration.evaluation_start
    ]
    control, control_qlike, control_mse = _score(declaration.estimators[0], origins)
    ewma, ewma_qlike, ewma_mse = _score(declaration.estimators[1], origins)
    comparable = control.failure is None and ewma.failure is None
    return Report(
        declaration,
        (control, ewma),
        len(origins),
        _compare(control_qlike, ewma_qlike) if comparable else None,
        _compare(control_mse, ewma_mse) if comparable else None,
    )
