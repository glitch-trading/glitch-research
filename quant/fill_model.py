from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Literal

EventKind = Literal["quote_touch", "trade_at_level", "trade_through", "level_cancellation", "midpoint"]
InputProvenance = Literal["synthetic", "exploratory"]


@dataclass(frozen=True)
class Event:
    time_ms: int
    kind: EventKind
    amount: Decimal | None

    def __post_init__(self) -> None:
        _timestamp(self.time_ms)
        if self.kind == "quote_touch":
            if self.amount is not None:
                raise ValueError("expected no quantity or price on a quote touch")
        elif self.kind in ("trade_at_level", "trade_through", "level_cancellation", "midpoint"):
            if not isinstance(self.amount, Decimal) or not self.amount.is_finite() or self.amount <= 0:
                raise ValueError("expected a positive finite Decimal trade size, cancellation size or midpoint")
        else:
            raise ValueError("expected quote_touch, trade_at_level, trade_through, level_cancellation or midpoint")


@dataclass(frozen=True)
class Episode:
    start_ms: int
    end_ms: int
    cancel_ms: int | None
    side: Literal["buy", "sell"]
    limit_price: Decimal
    queue_ahead: Decimal
    events: tuple[Event, ...]

    def __post_init__(self) -> None:
        _timestamp(self.start_ms)
        _timestamp(self.end_ms)
        if self.end_ms <= self.start_ms:
            raise ValueError("expected tape coverage after order entry")
        if self.cancel_ms is not None:
            _timestamp(self.cancel_ms)
            if not self.start_ms <= self.cancel_ms <= self.end_ms:
                raise ValueError("expected order cancellation within tape coverage")
        if self.side not in ("buy", "sell"):
            raise ValueError("expected order side buy or sell")
        if not _finite(self.limit_price) or self.limit_price <= 0:
            raise ValueError("expected a positive finite Decimal limit price")
        if not _finite(self.queue_ahead) or self.queue_ahead < 0:
            raise ValueError("expected a nonnegative finite Decimal queue ahead")
        if not isinstance(self.events, tuple) or any(not isinstance(event, Event) for event in self.events):
            raise ValueError("expected a tuple of normalized events for this order")
        if any(not self.start_ms < event.time_ms <= self.end_ms for event in self.events):
            raise ValueError("expected events after entry and within tape coverage")
        if any(a.time_ms > b.time_ms for a, b in zip(self.events, self.events[1:])):
            raise ValueError("expected chronological events in tape order")
        midpoints = [event.time_ms for event in self.events if event.kind == "midpoint"]
        if len(set(midpoints)) != len(midpoints):
            raise ValueError("expected at most one midpoint per timestamp")


@dataclass(frozen=True)
class GridPoint:
    horizon_ms: int
    cancellation_credit: Decimal

    def __post_init__(self) -> None:
        _positive_duration(self.horizon_ms)
        if not _finite(self.cancellation_credit) or not 0 <= self.cancellation_credit <= 1:
            raise ValueError("expected a finite Decimal cancellation credit in [0, 1]")


@dataclass(frozen=True)
class Declaration:
    evaluation_start_ms: int
    markout_lag_ms: int
    input_provenance: InputProvenance
    grid: tuple[GridPoint, ...]

    def __post_init__(self) -> None:
        _timestamp(self.evaluation_start_ms)
        _positive_duration(self.markout_lag_ms)
        if self.input_provenance not in ("synthetic", "exploratory"):
            raise ValueError("expected synthetic or exploratory input provenance")
        if (
            not isinstance(self.grid, tuple)
            or not self.grid
            or any(not isinstance(point, GridPoint) for point in self.grid)
            or len(set(self.grid)) != len(self.grid)
        ):
            raise ValueError("expected a nonempty tuple of unique declared grid points")


@dataclass(frozen=True)
class Estimate:
    fill_probability: Fraction | None
    mean_markout_bps: Fraction | None
    fills: int
    right_censored: int
    markouts: int
    episodes: int
    failure: Literal["no_episodes", "insufficient_followup"] | None


@dataclass(frozen=True)
class Trial:
    point: GridPoint
    fit: Estimate
    later: Estimate


@dataclass(frozen=True)
class Report:
    declaration: Declaration
    trials: tuple[Trial, ...]
    split_crossing_episodes: int
    input_provenance: InputProvenance
    provenance: Literal["model_assumption"] = field(init=False, default="model_assumption")
    float_values: tuple[str, ...] = field(init=False, default=())


def _finite(value: Decimal) -> bool:
    return isinstance(value, Decimal) and value.is_finite()


def _timestamp(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer timestamp in milliseconds")


def _positive_duration(value: int) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError("expected a positive integer duration in milliseconds")


def _first_execution(episode: Episode, point: GridPoint, stop_ms: int) -> int | None:
    ahead = Fraction(episode.queue_ahead)
    credit = Fraction(point.cancellation_credit)
    for event in episode.events:
        if event.time_ms > stop_ms or (episode.cancel_ms is not None and event.time_ms >= episode.cancel_ms):
            break
        if event.kind == "trade_through":
            return event.time_ms
        if event.amount is None:
            continue
        if event.kind == "trade_at_level":
            traded = Fraction(event.amount)
            if traded > ahead:
                return event.time_ms
            ahead -= traded
        elif event.kind == "level_cancellation":
            ahead = max(Fraction(), ahead - credit * Fraction(event.amount))
    return None


def _markout(episode: Episode, time_ms: int) -> Fraction | None:
    for event in episode.events:
        if event.time_ms > time_ms:
            break
        if event.time_ms == time_ms and event.kind == "midpoint" and event.amount is not None:
            side = 1 if episode.side == "buy" else -1
            return side * 10_000 * (Fraction(event.amount) / Fraction(episode.limit_price) - 1)
    return None


def _estimate(episodes: list[Episode], point: GridPoint, markout_lag_ms: int) -> Estimate:
    if not episodes:
        return Estimate(None, None, 0, 0, 0, 0, "no_episodes")
    fills: Counter[int] = Counter()
    exits: Counter[int] = Counter()
    markouts: list[Fraction] = []
    right_censored = 0
    for episode in episodes:
        target = episode.start_ms + point.horizon_ms
        stop = min(target, episode.end_ms)
        if episode.cancel_ms is not None:
            stop = min(stop, episode.cancel_ms)
        execution = _first_execution(episode, point, stop)
        if execution is None:
            exits[stop - episode.start_ms] += 1
            right_censored += int(stop < target or episode.cancel_ms == target)
            continue
        elapsed = execution - episode.start_ms
        exits[elapsed] += 1
        fills[elapsed] += 1
        markout = _markout(episode, execution + markout_lag_ms)
        if markout is not None:
            markouts.append(markout)

    at_risk = len(episodes)
    survival = Fraction(1)
    for elapsed in sorted(exits):
        survival *= Fraction(at_risk - fills[elapsed], at_risk)
        at_risk -= exits[elapsed]
    supported = point.horizon_ms in exits or survival == 0
    return Estimate(
        1 - survival if supported else None,
        sum(markouts, Fraction()) / len(markouts) if markouts else None,
        fills.total(),
        right_censored,
        len(markouts),
        len(episodes),
        None if supported else "insufficient_followup",
    )


def evaluate(episodes: tuple[Episode, ...], declaration: Declaration) -> Report:
    if not isinstance(episodes, tuple) or any(not isinstance(episode, Episode) for episode in episodes):
        raise ValueError("expected a tuple of queue episodes")
    earlier = [episode for episode in episodes if episode.end_ms < declaration.evaluation_start_ms]
    later = [episode for episode in episodes if episode.start_ms >= declaration.evaluation_start_ms]
    trials = tuple(
        Trial(
            point,
            _estimate(earlier, point, declaration.markout_lag_ms),
            _estimate(later, point, declaration.markout_lag_ms),
        )
        for point in declaration.grid
    )
    return Report(declaration, trials, len(episodes) - len(earlier) - len(later), declaration.input_provenance)
