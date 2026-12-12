from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from decimal import Decimal
from fractions import Fraction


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
