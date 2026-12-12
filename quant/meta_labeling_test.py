from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import pytest

from quant.meta_labeling import average_uniqueness, cusum_events


@pytest.mark.parametrize("threshold", [Decimal("0"), Decimal("-1"), Decimal("Infinity")])
def test_cusum_rejects_nonpositive_or_nonfinite_threshold(threshold: Decimal) -> None:
    with pytest.raises(ValueError):
        cusum_events([], threshold=threshold)


def test_cusum_rejects_nonfinite_return() -> None:
    with pytest.raises(ValueError):
        cusum_events([Decimal("NaN")], threshold=Decimal("0.1"))


def test_cusum_applies_drift_strict_crossing_and_reset_in_both_directions() -> None:
    returns = [Decimal(value) for value in ("0.15", "0.15", "0.15", "0.15", "-0.2", "-0.21")]
    assert cusum_events(returns, threshold=Decimal("0.1")) == (2, 5)


@pytest.mark.parametrize("interval", [(-1, 1), (2, 2), (3, 2), (False, 1)])
def test_average_uniqueness_rejects_invalid_interval(interval: tuple[int, int]) -> None:
    with pytest.raises(ValueError):
        average_uniqueness([interval])


def test_average_uniqueness_preserves_input_order_and_counts_shared_returns() -> None:
    intervals = [(2, 5), (0, 3), (2, 3), (10**12, 10**12 + 1), (5, 6)]
    assert average_uniqueness(intervals) == (
        Fraction(7, 9),
        Fraction(7, 9),
        Fraction(1, 3),
        Fraction(1),
        Fraction(1),
    )


def test_average_uniqueness_counts_identical_labels_separately() -> None:
    assert average_uniqueness([(0, 2), (0, 2)]) == (Fraction(1, 2), Fraction(1, 2))


def test_average_uniqueness_with_no_labels() -> None:
    assert average_uniqueness([]) == ()
