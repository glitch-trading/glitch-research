from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Literal

type Asset = Literal["BTC", "ETH", "SOL"]

_BAR_MS = 300_000
_ASSETS: tuple[Asset, Asset, Asset] = ("BTC", "ETH", "SOL")
_LOOKBACK_BARS: Literal[12] = 12


@dataclass(frozen=True)
class Snapshot:
    close_ms: int
    btc: Decimal
    eth: Decimal
    sol: Decimal

    def __post_init__(self) -> None:
        if type(self.close_ms) is not int or self.close_ms < 0 or self.close_ms % _BAR_MS:
            raise ValueError("expected an aligned UTC five-minute close in milliseconds")
        if any(type(price) is not Decimal or not price.is_finite() or price <= 0 for price in self.prices):
            raise ValueError("expected positive finite Decimal close prices")

    @property
    def prices(self) -> tuple[Decimal, Decimal, Decimal]:
        return (self.btc, self.eth, self.sol)


@dataclass(frozen=True)
class RelativeDriftConfig:
    source: Literal["synthetic", "candle_proxy"]
    cutoff_ms: int

    def __post_init__(self) -> None:
        if self.source not in ("synthetic", "candle_proxy"):
            raise ValueError("expected synthetic or explicitly proxy-labelled inputs")
        if type(self.cutoff_ms) is not int or self.cutoff_ms <= 0:
            raise ValueError("expected a positive cutoff in milliseconds")


@dataclass(frozen=True)
class RelativeDriftTrial:
    trial_id: str
    sign: Literal[1, -1]
    lookback_bars: Literal[12]


RELATIVE_DRIFT_TRIALS = (
    RelativeDriftTrial("relative-strength-12x5m-v1-positive", 1, _LOOKBACK_BARS),
    RelativeDriftTrial("relative-strength-12x5m-v1-negative", -1, _LOOKBACK_BARS),
)


@dataclass(frozen=True)
class AssetDrift:
    asset: Asset
    rank: int
    trailing_return: Fraction
    signed_returns: tuple[Fraction, Fraction]


@dataclass(frozen=True)
class RelativeDriftReport:
    config: RelativeDriftConfig
    start_close_ms: int
    end_close_ms: int
    assets: tuple[AssetDrift, ...]
    trials: tuple[RelativeDriftTrial, RelativeDriftTrial] = field(init=False, default=RELATIVE_DRIFT_TRIALS)
    float_statistics: tuple[()] = field(init=False, default=())


def relative_drift(config: RelativeDriftConfig, start: Snapshot, end: Snapshot) -> RelativeDriftReport:
    latest_close_ms = ((config.cutoff_ms - 1) // _BAR_MS) * _BAR_MS
    if end.close_ms != latest_close_ms:
        raise ValueError("expected the latest aligned close strictly before cutoff")
    if end.close_ms - start.close_ms != _LOOKBACK_BARS * _BAR_MS:
        raise ValueError("expected endpoints exactly twelve five-minute bars apart")

    returns = tuple(
        Fraction(closing) / Fraction(opening) - 1 for opening, closing in zip(start.prices, end.prices, strict=True)
    )
    center = sum(returns, Fraction(0)) / len(_ASSETS)
    positive, negative = RELATIVE_DRIFT_TRIALS
    assets = tuple(
        AssetDrift(
            asset,
            1 + sum(other > value for other in returns),
            value,
            (positive.sign * (value - center), negative.sign * (value - center)),
        )
        for asset, value in zip(_ASSETS, returns, strict=True)
    )
    return RelativeDriftReport(config, start.close_ms, end.close_ms, assets)
