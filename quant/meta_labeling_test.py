from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

from quant.meta_labeling import average_uniqueness, cusum_events, settlement_label, triple_barrier_label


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


@pytest.mark.parametrize("event", [(0, 0), (0, 3), (False, 2)])
def test_triple_barrier_rejects_invalid_event(event: tuple[int, int]) -> None:
    with pytest.raises(ValueError):
        label_path((Decimal(100), Decimal(110), Decimal(90)), event=event)


@pytest.mark.parametrize("bad_price", [Decimal("NaN"), Decimal(0)])
def test_triple_barrier_rejects_invalid_price_inside_event(bad_price: Decimal) -> None:
    with pytest.raises(ValueError):
        label_path((Decimal(100), Decimal(110), bad_price))


@pytest.mark.parametrize("stop_loss", [Decimal(0), Decimal("Infinity"), Decimal(10)])
def test_triple_barrier_rejects_invalid_lower_width(stop_loss: Decimal) -> None:
    with pytest.raises(ValueError):
        label_path((Decimal(100), Decimal(110), Decimal(90)), stop_loss=stop_loss)


def label_path(
    prices: Sequence[Decimal],
    *,
    event: tuple[int, int] = (0, 2),
    stop_loss: Decimal = Decimal("0.5"),
) -> tuple[int, tuple[int, int]]:
    return triple_barrier_label(
        prices, event=event, volatility=Decimal("0.1"), profit_take=Decimal(1), stop_loss=stop_loss
    )


@pytest.mark.parametrize(
    ("prices", "expected"),
    [
        (("100", "110", "95", "80"), (1, (0, 1))),
        (("100", "95", "110", "120"), (-1, (0, 1))),
        (("100", "109.999", "110", "80"), (0, (0, 2))),
    ],
)
def test_triple_barrier_uses_first_touch_before_settlement_without_rounding(
    prices: tuple[str, ...], expected: tuple[int, tuple[int, int]]
) -> None:
    with localcontext() as context:
        context.prec = 2
        assert label_path(tuple(map(Decimal, prices))) == expected


def test_settlement_label_keeps_full_interval_and_proxy_source_after_upper_touch() -> None:
    assert label_path((Decimal(100), Decimal(110), Decimal(90))) == (1, (0, 1))
    outcome = settlement_label(event=(0, 2), up_won=False, label_source="settlement_proxy")
    assert (outcome.direction, outcome.interval, outcome.label_source) == (-1, (0, 2), "settlement_proxy")
    assert average_uniqueness([outcome.interval, (1, 2)]) == (Fraction(3, 4), Fraction(1, 2))


def test_settlement_label_rejects_unknown_source() -> None:
    with pytest.raises(ValueError):
        settlement_label(event=(0, 2), up_won=True, label_source="unknown")  # type: ignore[arg-type]


def test_settlement_label_rejects_unresolved_outcome() -> None:
    with pytest.raises(ValueError):
        settlement_label(event=(0, 2), up_won=None, label_source="synthetic")  # type: ignore[arg-type]
