from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Literal


def cusum_events(returns: Sequence[Decimal], *, threshold: Decimal) -> tuple[int, ...]:
    if not isinstance(threshold, Decimal) or not threshold.is_finite() or threshold <= 0:
        raise ValueError("threshold must be a positive finite Decimal")
    cutoff = Fraction(threshold)
    zero = Fraction(0)
    upward = downward = zero
    events: list[int] = []
    for index, value in enumerate(returns):
        if not isinstance(value, Decimal) or not value.is_finite():
            raise ValueError(f"return at index {index} must be a finite Decimal")
        observed_return = Fraction(value)
        upward = max(zero, upward + observed_return - cutoff)
        downward = min(zero, downward + observed_return + cutoff)
        if upward > cutoff or downward < -cutoff:
            events.append(index)
            upward = downward = zero
    return tuple(events)


def average_uniqueness(intervals: Sequence[tuple[int, int]]) -> tuple[Fraction, ...]:
    changes: Counter[int] = Counter()
    for start, stop in intervals:
        if type(start) is not int or type(stop) is not int or not 0 <= start < stop:
            raise ValueError("each half-open interval must satisfy 0 <= start < stop with integer return indices")
        changes[start] += 1
        changes[stop] -= 1

    weight_before: dict[int, Fraction] = {}
    total = Fraction(0)
    previous = concurrent = 0
    for boundary in sorted(changes):
        if concurrent:
            total += Fraction(boundary - previous, concurrent)
        weight_before[boundary] = total
        concurrent += changes[boundary]
        previous = boundary
    return tuple((weight_before[stop] - weight_before[start]) / (stop - start) for start, stop in intervals)


type SettlementSource = Literal["synthetic", "settlement_proxy", "contract_outcome"]


@dataclass(frozen=True)
class SettlementLabel:
    direction: Literal[-1, 1]
    interval: tuple[int, int]
    label_source: SettlementSource


def _event_bounds(event: tuple[int, int]) -> tuple[int, int]:
    start, settlement = event
    if type(start) is not int or type(settlement) is not int or not 0 <= start < settlement:
        raise ValueError("event indices must be integers with 0 <= start < settlement")
    return start, settlement


def settlement_label(*, event: tuple[int, int], up_won: bool, label_source: SettlementSource) -> SettlementLabel:
    interval = _event_bounds(event)
    if type(up_won) is not bool:
        raise ValueError("up_won must be a resolved boolean contract outcome")
    if label_source not in ("synthetic", "settlement_proxy", "contract_outcome"):
        raise ValueError("label_source must be synthetic, settlement_proxy, or contract_outcome")
    return SettlementLabel(1 if up_won else -1, interval, label_source)


def triple_barrier_label(
    prices: Sequence[Decimal],
    *,
    event: tuple[int, int],
    volatility: Decimal,
    profit_take: Decimal,
    stop_loss: Decimal,
) -> tuple[Literal[-1, 0, 1], tuple[int, int]]:
    start, settlement = _event_bounds(event)
    if settlement >= len(prices):
        raise ValueError("prices must include the settlement index")
    for name, value in (("volatility", volatility), ("profit_take", profit_take), ("stop_loss", stop_loss)):
        if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
            raise ValueError(f"{name} must be a positive finite Decimal")
    lower_width = Fraction(stop_loss) * Fraction(volatility)
    if lower_width >= 1:
        raise ValueError("stop_loss times volatility must be less than 1")
    for index in range(start, settlement + 1):
        price = prices[index]
        if not isinstance(price, Decimal) or not price.is_finite() or price <= 0:
            raise ValueError(f"price at index {index} must be a positive finite Decimal")

    entry = Fraction(prices[start])
    upper = entry * (1 + Fraction(profit_take) * Fraction(volatility))
    lower = entry * (1 - lower_width)
    for index in range(start + 1, settlement):
        price_at_index = Fraction(prices[index])
        if price_at_index >= upper:
            return 1, (start, index)
        if price_at_index <= lower:
            return -1, (start, index)
    return 0, (start, settlement)
