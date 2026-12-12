from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Final, Literal

from quant.momentum_drift import Close, MomentumConfig

type Feature = Literal["return", "bar-sign", "volume-interaction"]

_BAR_MS = 300_000
_LOOKBACKS = (1, 3, 6, 12)
_BASELINE_BARS = 12


@dataclass(frozen=True)
class VolumeBar:
    close: Close
    base_volume: Decimal
    volume_available_ms: int

    def __post_init__(self) -> None:
        if type(self.base_volume) is not Decimal or not self.base_volume.is_finite() or self.base_volume < 0:
            raise ValueError("expected finite nonnegative Decimal base volume")
        if type(self.volume_available_ms) is not int or self.volume_available_ms < self.close.close_ms:
            raise ValueError("expected completed-bar volume availability at or after the close")


@dataclass(frozen=True)
class BarTrial:
    trial_id: str
    feature: Feature
    lookback_bars: int
    sign: Literal[1, -1]


_FEATURE_LOOKBACKS: tuple[tuple[Feature, tuple[int, ...]], ...] = (
    ("return", _LOOKBACKS),
    ("bar-sign", (1,)),
    ("volume-interaction", _LOOKBACKS),
)
_SIGNS: tuple[tuple[str, Literal[1, -1]], ...] = (("positive", 1), ("negative", -1))

BAR_DRIFT_TRIALS: Final = tuple(
    BarTrial(f"bar-drift-{feature}-{lookback}x5m-v1-{direction}", feature, lookback, sign)
    for feature, lookbacks in _FEATURE_LOOKBACKS
    for lookback in lookbacks
    for direction, sign in _SIGNS
)


@dataclass(frozen=True)
class BarEstimate:
    trial: BarTrial
    value: Fraction


@dataclass(frozen=True)
class BarDriftReport:
    config: MomentumConfig
    end_close_ms: int
    relative_volume: Fraction
    estimates: tuple[BarEstimate, ...]
    float_statistics: tuple[()] = field(init=False, default=())


def bar_drift(config: MomentumConfig, bars: tuple[VolumeBar, ...]) -> BarDriftReport:
    if len(bars) != _BASELINE_BARS + 1:
        raise ValueError("expected twelve preceding bars and one current five-minute bar")
    end = bars[-1].close
    latest_close_ms = ((config.cutoff_ms - 1) // _BAR_MS) * _BAR_MS
    if end.close_ms != latest_close_ms:
        raise ValueError("expected the latest aligned close strictly before cutoff")
    for lag, bar in enumerate(reversed(bars)):
        if bar.close.close_ms != end.close_ms - lag * _BAR_MS:
            raise ValueError("expected ordered contiguous five-minute bars")
        if max(bar.close.available_ms, bar.volume_available_ms) >= config.cutoff_ms:
            raise ValueError("expected each close and volume to be available strictly before cutoff")

    baseline_volume = sum((Fraction(bar.base_volume) for bar in bars[:-1]), Fraction(0))
    if baseline_volume == 0:
        raise ValueError("expected positive total volume over the twelve preceding bars")

    relative_volume = Fraction(bars[-1].base_volume) * _BASELINE_BARS / baseline_volume
    returns = {lag: Fraction(end.price) / Fraction(bars[-1 - lag].close.price) - 1 for lag in _LOOKBACKS}
    bar_sign = Fraction(int(returns[1] > 0) - int(returns[1] < 0))
    features: dict[Feature, dict[int, Fraction]] = {
        "return": returns,
        "bar-sign": {1: bar_sign},
        "volume-interaction": {lag: value * relative_volume for lag, value in returns.items()},
    }
    estimates = tuple(
        BarEstimate(trial, trial.sign * features[trial.feature][trial.lookback_bars]) for trial in BAR_DRIFT_TRIALS
    )
    return BarDriftReport(config, end.close_ms, relative_volume, estimates)
