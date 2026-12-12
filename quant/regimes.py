from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise
from math import fsum, isfinite, log, log1p, pi, sqrt
from typing import Literal

from quant.volatility import SECONDS, Asset, Close, PriceRole, _validate_timestamp


@dataclass(frozen=True, slots=True, kw_only=True)
class Declaration:
    asset: Asset
    price_role: PriceRole
    evaluation_start: int
    lookback_returns: int
    thresholds: tuple[float, ...]

    def __post_init__(self) -> None:
        _validate_timestamp(self.evaluation_start)
        if self.asset not in ("BTC", "ETH", "SOL"):
            raise ValueError("expected asset BTC, ETH or SOL")
        if self.price_role not in ("synthetic", "settlement_proxy"):
            raise ValueError("expected price role synthetic or settlement_proxy")
        if type(self.lookback_returns) is not int or self.lookback_returns < 2:
            raise ValueError("expected at least two prior returns")
        if type(self.thresholds) is not tuple or not self.thresholds:
            raise ValueError("expected a nonempty tuple of frozen jump thresholds")
        if any(type(value) is not float or not isfinite(value) or value <= 0 for value in self.thresholds):
            raise ValueError("expected positive finite float jump thresholds")
        if len(set(self.thresholds)) != len(self.thresholds):
            raise ValueError("expected distinct jump thresholds")


@dataclass(frozen=True, slots=True)
class JumpSignal:
    timestamp: int
    score: float | None
    jump_share: float | None
    realized_sigma: Decimal
    bipower_sigma: Decimal

    def flagged(self, threshold: float) -> bool | None:
        if type(threshold) is not float or not isfinite(threshold) or threshold <= 0:
            raise ValueError("expected a positive finite float jump threshold")
        return None if self.score is None else self.score > threshold

    def sigma(self, threshold: float) -> Decimal | None:
        flagged = self.flagged(threshold)
        if flagged is None:
            return None
        return self.bipower_sigma if flagged else self.realized_sigma


@dataclass(frozen=True, slots=True)
class Trial:
    threshold: float
    eligible: int
    unavailable: int
    kept: int
    skipped: int
    unfiltered_mean: Fraction | None
    kept_mean: Fraction | None
    skipped_mean: Fraction | None
    status: Literal["no_scored_rows", "single_group", "measured"]


@dataclass(frozen=True, slots=True)
class Report:
    declaration: Declaration
    trials: tuple[Trial, ...]
    history: Literal["exploratory"] = field(default="exploratory", init=False)
    score_target: str = field(default="next-minute absolute simple return", init=False)
    sigma_units: str = field(default="log-return standard deviation per minute", init=False)
    float_values: str = field(
        default="thresholds, log returns, bipower products, variances, jump scores, jump shares and pre-export sigmas",
        init=False,
    )

    def __post_init__(self) -> None:
        if tuple(trial.threshold for trial in self.trials) != self.declaration.thresholds:
            raise ValueError("expected exactly one trial per declared threshold, in declaration order")


def _log_return(price_ratio: Fraction) -> float:
    if Fraction(1, 2) <= price_ratio <= 2:
        value = log1p(float(price_ratio - 1))
    else:
        value = log(price_ratio.numerator) - log(price_ratio.denominator)
    if price_ratio != 1 and (not isfinite(value) or value * value == 0):
        raise ValueError("log return is outside the supported statistical range")
    return value


def _sigma(variance: float) -> Decimal:
    sigma = sqrt(variance)
    exact = Decimal.from_float(sigma)
    if not exact.is_finite() or float(exact) != sigma:
        raise ArithmeticError("expected an exact binary64 sigma round trip")
    return exact


def _indexed_signals(declaration: Declaration, closes: Sequence[Close]) -> Iterator[tuple[int, JumpSignal]]:
    history: deque[float] = deque(maxlen=declaration.lookback_returns)
    for index, (previous, current) in enumerate(pairwise(closes), start=1):
        if current.timestamp - previous.timestamp != SECONDS:
            raise ValueError("expected contiguous, strictly increasing minute closes")
        current_return = _log_return(Fraction(current.price) / Fraction(previous.price))
        if len(history) == declaration.lookback_returns:
            local_scale = fsum(abs(left * right) for left, right in pairwise(history)) / (len(history) - 1)
            score = abs(current_return) / sqrt(local_scale) if local_scale else None
            window = (*history, current_return)
            realized = fsum(value * value for value in window) / len(window)
            bipower = pi / 2 * fsum(abs(left * right) for left, right in pairwise(window)) / (len(window) - 1)
            share = max(0.0, (realized - bipower) / realized) if realized else None
            yield index, JumpSignal(current.timestamp, score, share, _sigma(realized), _sigma(pi / 2 * local_scale))
        history.append(current_return)


def jump_signals(declaration: Declaration, closes: Sequence[Close]) -> tuple[JumpSignal, ...]:
    return tuple(signal for _, signal in _indexed_signals(declaration, closes))


def evaluate(declaration: Declaration, closes: Sequence[Close]) -> Report:
    scored: list[tuple[float, Fraction]] = []
    unavailable = 0
    for index, signal in _indexed_signals(declaration, closes):
        if signal.timestamp < declaration.evaluation_start or index + 1 == len(closes):
            continue
        if signal.score is None:
            unavailable += 1
            continue
        target = abs(Fraction(closes[index + 1].price) / Fraction(closes[index].price) - 1)
        scored.append((signal.score, target))

    trials: list[Trial] = []
    baseline = sum((target for _, target in scored), Fraction())
    for threshold in declaration.thresholds:
        skipped = [target for score, target in scored if score > threshold]
        kept_count = len(scored) - len(skipped)
        skipped_total = sum(skipped, Fraction())
        status: Literal["no_scored_rows", "single_group", "measured"]
        if not scored:
            status = "no_scored_rows"
        else:
            status = "measured" if kept_count and skipped else "single_group"
        trials.append(
            Trial(
                threshold,
                len(scored) + unavailable,
                unavailable,
                kept_count,
                len(skipped),
                baseline / len(scored) if scored else None,
                (baseline - skipped_total) / kept_count if kept_count else None,
                skipped_total / len(skipped) if skipped else None,
                status,
            )
        )
    return Report(declaration, tuple(trials))
