from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Literal

type Lookback = Literal[12, 48]

_BAR_MS = 300_000


@dataclass(frozen=True)
class MomentumConfig:
    asset: Literal["BTC", "ETH", "SOL"]
    source: Literal["synthetic", "candle_proxy"]
    cutoff_ms: int

    def __post_init__(self) -> None:
        if self.asset not in ("BTC", "ETH", "SOL"):
            raise ValueError("expected BTC, ETH or SOL")
        if self.source not in ("synthetic", "candle_proxy"):
            raise ValueError("expected synthetic or explicitly proxy-labelled inputs")
        if type(self.cutoff_ms) is not int or self.cutoff_ms <= 0:
            raise ValueError("expected a positive cutoff in milliseconds")


@dataclass(frozen=True)
class Close:
    close_ms: int
    available_ms: int
    price: Decimal

    def __post_init__(self) -> None:
        if type(self.close_ms) is not int or self.close_ms < 0 or self.close_ms % _BAR_MS:
            raise ValueError("expected an aligned UTC five-minute close in milliseconds")
        if type(self.available_ms) is not int or self.available_ms < self.close_ms:
            raise ValueError("expected close availability at or after the close")
        if type(self.price) is not Decimal or not self.price.is_finite() or self.price <= 0:
            raise ValueError("expected a positive finite Decimal close price")


@dataclass(frozen=True)
class ReturnScale:
    lookback_bars: Lookback
    available_ms: int
    sigma: Decimal

    def __post_init__(self) -> None:
        if type(self.lookback_bars) is not int or self.lookback_bars not in (12, 48):
            raise ValueError("expected a declared lookback of 12 or 48 five-minute bars")
        if type(self.available_ms) is not int or self.available_ms < 0:
            raise ValueError("expected nonnegative scale availability in milliseconds")
        if type(self.sigma) is not Decimal or not self.sigma.is_finite() or self.sigma <= 0:
            raise ValueError("expected a positive finite Decimal return scale")


@dataclass(frozen=True)
class MomentumTrial:
    trial_id: str
    lookback_bars: Lookback
    coefficient: Literal[1, -1]


MOMENTUM_TRIALS = (
    MomentumTrial("trailing-drift-12x5m-v1-positive", 12, 1),
    MomentumTrial("trailing-drift-12x5m-v1-negative", 12, -1),
    MomentumTrial("trailing-drift-48x5m-v1-positive", 48, 1),
    MomentumTrial("trailing-drift-48x5m-v1-negative", 48, -1),
)


@dataclass(frozen=True)
class MomentumEstimate:
    trial: MomentumTrial
    logit_offset: Fraction


@dataclass(frozen=True)
class MomentumReport:
    config: MomentumConfig
    start: Close
    end: Close
    scale: ReturnScale
    trailing_return: Fraction
    estimates: tuple[MomentumEstimate, ...]
    float_statistics: tuple[()] = field(init=False, default=())


def momentum_drift(config: MomentumConfig, start: Close, end: Close, scale: ReturnScale) -> MomentumReport:
    latest_close_ms = ((config.cutoff_ms - 1) // _BAR_MS) * _BAR_MS
    if end.close_ms != latest_close_ms:
        raise ValueError("expected the latest aligned close strictly before cutoff")
    if end.close_ms - start.close_ms != scale.lookback_bars * _BAR_MS:
        raise ValueError("expected endpoints exactly one declared lookback apart")
    if max(start.available_ms, end.available_ms, scale.available_ms) >= config.cutoff_ms:
        raise ValueError("expected both closes and the return scale to be available strictly before cutoff")

    trailing_return = Fraction(end.price) / Fraction(start.price) - 1
    normalized_return = trailing_return / Fraction(scale.sigma)
    estimates = tuple(
        MomentumEstimate(trial, trial.coefficient * normalized_return)
        for trial in MOMENTUM_TRIALS
        if trial.lookback_bars == scale.lookback_bars
    )
    return MomentumReport(config, start, end, scale, trailing_return, estimates)
