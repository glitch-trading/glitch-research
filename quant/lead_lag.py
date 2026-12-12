from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from math import sqrt
from typing import Literal

Clock = Literal["event", "receipt"]
Target = Literal["ETH", "SOL"]
Failure = Literal["no_overlap", "zero_variation"]
Interval = tuple[int, int, Fraction]


@dataclass(frozen=True)
class Tick:
    event_ms: int
    receipt_ms: int
    price: Decimal

    def __post_init__(self) -> None:
        if type(self.event_ms) is not int or type(self.receipt_ms) is not int:
            raise ValueError("expected integer timestamps in milliseconds")
        if not 0 <= self.event_ms <= self.receipt_ms:
            raise ValueError("expected nonnegative event time no later than receipt time")
        if not isinstance(self.price, Decimal) or not self.price.is_finite() or self.price <= 0:
            raise ValueError("expected a positive finite Decimal price")


@dataclass(frozen=True)
class LeadLagDeclaration:
    start_ms: int
    block_ms: int
    lags_ms: tuple[int, ...]
    placebo_shifts_ms: tuple[int, ...]
    clock_uncertainty_ms: int

    def __post_init__(self) -> None:
        if type(self.start_ms) is not int or self.start_ms < 0:
            raise ValueError("expected a nonnegative integer start in milliseconds")
        if type(self.block_ms) is not int or self.block_ms <= 0:
            raise ValueError("expected a positive integer block length in milliseconds")
        if type(self.clock_uncertainty_ms) is not int or self.clock_uncertainty_ms < 0:
            raise ValueError("expected a nonnegative integer clock uncertainty in milliseconds")
        _validate_grid(self.lags_ms)
        _validate_grid(self.placebo_shifts_ms)
        if 0 not in self.lags_ms or any(abs(lag) >= self.block_ms for lag in self.lags_ms):
            raise ValueError("expected a lag grid containing zero within the block length")
        if any(abs(shift) <= max(self.lags_ms) - min(self.lags_ms) for shift in self.placebo_shifts_ms):
            raise ValueError("expected placebo shifts outside the span of the lag grid")


@dataclass(frozen=True)
class Trial:
    target: Target
    clock: Clock
    block: int
    placebo_shift_ms: int
    lag_ms: int
    overlapping_pairs: int
    score: Decimal | None
    failure: Failure | None


@dataclass(frozen=True)
class Stability:
    target: Target
    clock: Clock
    first_peak_ms: int | None
    next_peak_ms: int | None
    next_score_at_first_peak: Decimal | None


@dataclass(frozen=True)
class LeadLagReport:
    declaration: LeadLagDeclaration
    trials: tuple[Trial, ...]
    stability: tuple[Stability, ...]
    history: Literal["exploratory"] = "exploratory"
    price_role: Literal["same_venue_proxy"] = "same_venue_proxy"
    float_fields: tuple[Literal["score"], ...] = ("score",)


def study_lead_lag(
    declaration: LeadLagDeclaration,
    *,
    btc: tuple[Tick, ...],
    eth: tuple[Tick, ...],
    sol: tuple[Tick, ...],
) -> LeadLagReport:
    clocks: tuple[Clock, ...] = ("event", "receipt")
    btc_timed = {clock: _ordered_prices(btc, clock) for clock in clocks}
    trials: list[Trial] = []
    stability: list[Stability] = []
    targets: tuple[tuple[Target, tuple[Tick, ...]], ...] = (("ETH", eth), ("SOL", sol))
    for target, ticks in targets:
        for clock in clocks:
            target_timed = _ordered_prices(ticks, clock)
            observed: list[list[Trial]] = []
            for block in (0, 1):
                start = declaration.start_ms + block * declaration.block_ms
                end = start + declaration.block_ms
                left = _increments(btc_timed[clock], start, end, 0)
                for shift in (0, *declaration.placebo_shifts_ms):
                    right = _increments(target_timed, start, end, shift)
                    rows = [
                        Trial(target, clock, block, shift, lag, *_contrast(left, right, lag))
                        for lag in declaration.lags_ms
                    ]
                    trials.extend(rows)
                    if shift == 0:
                        observed.append(rows)
            first_peak = _peak(observed[0])
            next_score = next((row.score for row in observed[1] if row.lag_ms == first_peak), None)
            stability.append(Stability(target, clock, first_peak, _peak(observed[1]), next_score))
    return LeadLagReport(declaration, tuple(trials), tuple(stability))


def _validate_grid(grid: tuple[int, ...]) -> None:
    if type(grid) is not tuple or not grid or any(type(value) is not int for value in grid):
        raise ValueError("expected a nonempty tuple of integer milliseconds")
    if any(left >= right for left, right in zip(grid, grid[1:])):
        raise ValueError("expected grid points in strictly increasing order")


def _ordered_prices(ticks: tuple[Tick, ...], clock: Clock) -> list[tuple[int, Decimal]]:
    timed = [(tick.event_ms if clock == "event" else tick.receipt_ms, tick.price) for tick in ticks]
    timed.sort(key=lambda tick: tick[0])
    if any(left[0] == right[0] for left, right in zip(timed, timed[1:])):
        raise ValueError(f"expected unique {clock} timestamps per asset")
    return timed


def _increments(prices: list[tuple[int, Decimal]], start: int, end: int, shift: int) -> list[Interval]:
    points = [(time + shift, Fraction(price)) for time, price in prices if start <= time + shift < end]
    return [(left, right, current - previous) for (left, previous), (right, current) in zip(points, points[1:])]


def _contrast(left: list[Interval], right: list[Interval], lag: int) -> tuple[int, Decimal | None, Failure | None]:
    pairs = 0
    covariance = Fraction(0)
    i = j = 0
    while i < len(left) and j < len(right):
        x_start, x_end, dx = left[i]
        y_start, y_end, dy = right[j]
        y_start -= lag
        y_end -= lag
        if x_start < y_end and y_start < x_end:
            pairs += 1
            covariance += dx * dy
        if x_end <= y_end:
            i += 1
        if y_end <= x_end:
            j += 1
    if not pairs:
        return 0, None, "no_overlap"
    variation = sum(dx**2 for _, _, dx in left) * sum(dy**2 for _, _, dy in right)
    if not variation:
        return pairs, None, "zero_variation"
    magnitude = sqrt(float(covariance**2 / variation))
    score = -magnitude if covariance < 0 else magnitude
    encoded = Decimal.from_float(score)
    if float(encoded).hex() != score.hex():
        raise ArithmeticError("expected an exact binary64 score round trip")
    return pairs, encoded, None


def _peak(trials: list[Trial]) -> int | None:
    scores = {trial.lag_ms: trial.score.copy_abs() for trial in trials if trial.score is not None}
    maximum = max(scores.values(), default=Decimal(0))
    peaks = [lag for lag, score in scores.items() if score == maximum and score != 0]
    return peaks[0] if len(peaks) == 1 else None
