from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal
from fractions import Fraction

import pytest

from quant.order_flow import (
    BookImbalance,
    BookLevel,
    BookUpdate,
    FlowWindow,
    OrderFlowFeatures,
    SignedTrade,
    order_flow_features,
)

WINDOW = FlowWindow(window_ms=500, measured_latency_ms=25, delay_ms=1025)


def book(time_ms: int, bid: int = 100, ask: int = 110, both_sizes: int = 2, *, levels: int = 1) -> BookUpdate:
    return BookUpdate(
        time_ms,
        tuple(BookLevel(Decimal(bid - level), Decimal(both_sizes + level)) for level in range(levels)),
        tuple(BookLevel(Decimal(ask + level), Decimal(both_sizes + level)) for level in range(levels)),
    )


def features(
    *,
    bbo: Iterable[BookUpdate] = (),
    snapshots: Iterable[BookUpdate] = (),
    trades: Iterable[SignedTrade] = (),
) -> OrderFlowFeatures:
    return order_flow_features(WINDOW, as_of_ms=3025, bbo=bbo, snapshots=snapshots, trades=trades)


@pytest.mark.parametrize(
    ("window_ms", "latency_ms", "delay_ms"), [(500, 0, 999), (500, 25, 1000), (500, -1, 1000), (0, 0, 1000)]
)
def test_invalid_window_is_rejected(window_ms: int, latency_ms: int, delay_ms: int) -> None:
    with pytest.raises(ValueError):
        FlowWindow(window_ms=window_ms, measured_latency_ms=latency_ms, delay_ms=delay_ms)


@pytest.mark.parametrize(
    ("bid", "ask", "bid_size", "ask_size", "expected"),
    [
        (101, 110, 4, 2, Fraction(4, 3)),
        (99, 110, 4, 2, Fraction(-2, 3)),
        (100, 110, 4, 2, Fraction(2, 3)),
        (100, 111, 2, 4, Fraction(2, 3)),
        (100, 109, 2, 4, Fraction(-4, 3)),
        (100, 110, 2, 4, Fraction(-2, 3)),
    ],
)
def test_bbo_ofi_price_branches(bid: int, ask: int, bid_size: int, ask_size: int, expected: Fraction) -> None:
    update = BookUpdate(
        2000, (BookLevel(Decimal(bid), Decimal(bid_size)),), (BookLevel(Decimal(ask), Decimal(ask_size)),)
    )
    assert features(bbo=[book(1500), update]).bbo_ofi == BookImbalance((expected,), approximate=False)


def test_snapshot_levels_share_average_depth() -> None:
    baseline = book(1500, levels=5)
    update = book(2000, bid=101, levels=5)
    assert features(snapshots=[baseline, update]).snapshot_ofi == BookImbalance(
        tuple(Fraction(size, 4) for size in (2, 3, 4, 5, 6)), approximate=True
    )


def test_book_imbalance_sums_updates_and_uses_mean_event_depth() -> None:
    opening = book(1500)
    bid_up = book(2000, bid=101)
    bid_down_with_larger_queues = book(2000, both_sizes=4)
    assert features(bbo=[opening, bid_up, bid_down_with_larger_queues]).bbo_ofi == BookImbalance(
        (Fraction(-2, 3),), approximate=False
    )


def test_trades_use_only_declared_sides_without_ordering_ties() -> None:
    trades = [
        SignedTrade(1700, "A", Decimal("0.1")),
        SignedTrade(1700, "B", Decimal("0.2")),
        SignedTrade(1700, "buy", Decimal("20")),
    ]
    assert (
        features(trades=trades) == features(trades=reversed(trades)) == OrderFlowFeatures(None, None, Fraction(1, 3), 1)
    )


def test_only_unknown_sides_leave_tfi_unavailable() -> None:
    assert features(trades=[SignedTrade(2000, "?", Decimal(1))]) == OrderFlowFeatures(None, None, None, 1)


def test_receipt_window_excludes_future_and_lower_boundary() -> None:
    bbo = [book(1500), book(2000, bid=101)]
    snapshots = [book(1500, levels=5), book(2000, bid=101, levels=5)]
    trades = [SignedTrade(2000, "B", Decimal(1))]
    actual = features(
        bbo=[*bbo, book(2001, ask=101 + 1)],
        snapshots=[*snapshots, book(2001, ask=102, levels=5)],
        trades=[SignedTrade(1500, "A", Decimal(99)), *trades, SignedTrade(2001, "A", Decimal(99))],
    )
    assert actual == features(bbo=bbo, snapshots=snapshots, trades=trades)
    assert actual.tfi == 1


def test_book_window_without_opening_state_is_unavailable() -> None:
    assert features(bbo=[book(1501), book(2000, bid=101)]).bbo_ofi is None


def test_book_window_without_updates_is_unavailable() -> None:
    assert features(bbo=[book(1500)]).bbo_ofi is None


def test_unordered_book_receipts_are_rejected() -> None:
    with pytest.raises(ValueError):
        features(bbo=[book(2000), book(1500)])


def test_wrong_depth_is_rejected() -> None:
    with pytest.raises(ValueError):
        features(snapshots=[book(1500), book(2000)])


@pytest.mark.parametrize("size", [Decimal(0), Decimal("NaN")])
def test_invalid_size_is_rejected(size: Decimal) -> None:
    with pytest.raises(ValueError):
        SignedTrade(2000, "B", size)


def test_invalid_receipt_is_rejected() -> None:
    with pytest.raises(ValueError):
        book(-1)


def test_crossed_book_is_rejected() -> None:
    with pytest.raises(ValueError):
        book(1500, bid=110)


def test_misordered_book_levels_are_rejected() -> None:
    snapshot = book(1500, levels=5)
    with pytest.raises(ValueError):
        BookUpdate(snapshot.received_ms, tuple(reversed(snapshot.bids)), snapshot.asks)


def test_invalid_as_of_is_rejected() -> None:
    with pytest.raises(ValueError):
        order_flow_features(WINDOW, as_of_ms=-1, bbo=[], snapshots=[], trades=[])
