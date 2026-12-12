from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from math import fsum, isfinite
from typing import Literal

_HOUR_MS = 3_600_000


@dataclass(frozen=True)
class HourBar:
    start_ms: int
    open_price: Decimal
    close_price: Decimal

    def __post_init__(self) -> None:
        if type(self.start_ms) is not int or self.start_ms < 0 or self.start_ms % _HOUR_MS:
            raise ValueError("expected an aligned UTC hour start in milliseconds")
        if any(
            type(price) is not Decimal or not price.is_finite() or price <= 0
            for price in (self.open_price, self.close_price)
        ):
            raise ValueError("expected positive finite Decimal bar prices")


@dataclass(frozen=True)
class HourDriftConfig:
    asset: Literal["BTC", "ETH", "SOL"]
    source: Literal["synthetic", "hyperliquid_proxy"]
    cutoff_ms: int

    def __post_init__(self) -> None:
        if self.asset not in ("BTC", "ETH", "SOL"):
            raise ValueError("expected BTC, ETH or SOL")
        if self.source not in ("synthetic", "hyperliquid_proxy"):
            raise ValueError("expected synthetic or explicitly proxy-labelled data")
        if type(self.cutoff_ms) is not int or self.cutoff_ms <= 0:
            raise ValueError("expected positive cutoff in milliseconds")


@dataclass(frozen=True)
class HourDriftTrial:
    trial_id: str
    sign: Literal[1, -1]


HOUR_DRIFT_TRIALS = (
    HourDriftTrial("utc-hour-eb-v1-positive", 1),
    HourDriftTrial("utc-hour-eb-v1-negative", -1),
)


@dataclass(frozen=True)
class HourEstimate:
    utc_hour: int
    count: int
    mean_return: Decimal | None
    weight: Decimal
    shrunk_return: Decimal
    signed_returns: tuple[Decimal, Decimal]


@dataclass(frozen=True)
class HourDriftFit:
    config: HourDriftConfig
    prior_variance: Decimal
    pooled_return_variance: Decimal
    hours: tuple[HourEstimate, ...]
    trials: tuple[HourDriftTrial, HourDriftTrial] = field(init=False, default=HOUR_DRIFT_TRIALS)
    float_statistics: str = field(
        init=False,
        default="Bar returns, hourly means, variances, shrinkage weights and signed estimates use binary64 internally.",
    )


def _decimal(value: float) -> Decimal:
    if not isfinite(value):
        raise ArithmeticError("expected finite hour drift statistics")
    encoded = Decimal.from_float(value)
    if float(encoded) != value:
        raise ArithmeticError("expected an exact binary64 round trip")
    return encoded


def fit_hour_drift(config: HourDriftConfig, bars: Sequence[HourBar]) -> HourDriftFit:
    returns: list[list[float]] = [[] for _ in range(24)]
    seen: set[int] = set()
    for bar in bars:
        if bar.start_ms + _HOUR_MS >= config.cutoff_ms:
            raise ValueError("expected bar closes strictly before the declared cutoff")
        if bar.start_ms in seen:
            raise ValueError("expected unique hourly bars for the declared asset")
        seen.add(bar.start_ms)
        exact_return = (Fraction(bar.close_price) - Fraction(bar.open_price)) / Fraction(bar.open_price)
        bar_return = float(exact_return)
        if exact_return and not bar_return:
            raise ArithmeticError("bar return underflows binary64")
        returns[bar.start_ms // _HOUR_MS % 24].append(bar_return)

    replicated = [values for values in returns if len(values) >= 2]
    if len(replicated) < 2:
        raise ValueError("expected at least two UTC hours with repeated returns")
    means = [fsum(values) / len(values) for values in replicated]
    residuals = ((value - mean) ** 2 for values, mean in zip(replicated, means, strict=True) for value in values)
    pooled_variance = fsum(residuals) / sum(len(values) - 1 for values in replicated)
    prior_variance = max(
        0.0,
        fsum(mean**2 - pooled_variance / len(values) for values, mean in zip(replicated, means, strict=True))
        / len(replicated),
    )

    hours = []
    for hour, values in enumerate(returns):
        count = len(values)
        mean = fsum(values) / count if count else None
        weight = prior_variance / (prior_variance + pooled_variance / count) if count >= 2 and prior_variance else 0.0
        estimate = weight * mean if mean is not None else 0.0
        positive, negative = HOUR_DRIFT_TRIALS
        hours.append(
            HourEstimate(
                hour,
                count,
                _decimal(mean) if mean is not None else None,
                _decimal(weight),
                _decimal(estimate),
                (_decimal(positive.sign * estimate), _decimal(negative.sign * estimate)),
            )
        )
    return HourDriftFit(config, _decimal(prior_variance), _decimal(pooled_variance), tuple(hours))
