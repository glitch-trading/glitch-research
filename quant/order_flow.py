from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction


def _validate_receipt_ms(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer timestamp in milliseconds")


def _validate_positive_decimal(value: Decimal, field: str) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
        raise ValueError(f"expected a positive finite Decimal for {field}")


@dataclass(frozen=True, slots=True, kw_only=True)
class FlowWindow:
    window_ms: int
    measured_latency_ms: int
    delay_ms: int

    def __post_init__(self) -> None:
        if type(self.window_ms) is not int or self.window_ms <= 0:
            raise ValueError("expected a positive integer window in milliseconds")
        if type(self.measured_latency_ms) is not int or self.measured_latency_ms < 0:
            raise ValueError("expected a nonnegative integer measured latency in milliseconds")
        if type(self.delay_ms) is not int or self.delay_ms < 1000 + self.measured_latency_ms:
            raise ValueError("expected a delay of at least 1000 ms plus measured latency")


@dataclass(frozen=True, slots=True)
class BookLevel:
    price: Decimal
    size: Decimal

    def __post_init__(self) -> None:
        _validate_positive_decimal(self.price, "book price")
        _validate_positive_decimal(self.size, "book size")


@dataclass(frozen=True, slots=True)
class BookUpdate:
    received_ms: int
    bids: tuple[BookLevel, ...]
    asks: tuple[BookLevel, ...]

    def __post_init__(self) -> None:
        _validate_receipt_ms(self.received_ms)
        if not self.bids or not self.asks or self.bids[0].price >= self.asks[0].price:
            raise ValueError("expected nonempty bid and ask queues with an uncrossed spread")
        if any(near.price <= far.price for near, far in zip(self.bids, self.bids[1:])) or any(
            near.price >= far.price for near, far in zip(self.asks, self.asks[1:])
        ):
            raise ValueError("expected book levels in strictly decreasing bid and increasing ask price order")


@dataclass(frozen=True, slots=True)
class SignedTrade:
    received_ms: int
    side: str
    size: Decimal

    def __post_init__(self) -> None:
        _validate_receipt_ms(self.received_ms)
        _validate_positive_decimal(self.size, "trade size")


@dataclass(frozen=True, slots=True)
class BookImbalance:
    levels: tuple[Fraction, ...]
    approximate: bool


@dataclass(frozen=True, slots=True)
class OrderFlowFeatures:
    bbo_ofi: BookImbalance | None
    snapshot_ofi: BookImbalance | None
    tfi: Fraction | None
    unknown_side_count: int


def _book_imbalance(
    updates: Iterable[BookUpdate], start_ms: int, cutoff_ms: int, *, depth: int, approximate: bool
) -> BookImbalance | None:
    previous: BookUpdate | None = None
    has_opening_state = False
    sums = [Fraction()] * depth
    total_two_sided_size = Fraction()
    event_count = 0
    for update in updates:
        if update.received_ms > cutoff_ms:
            continue
        if len(update.bids) != depth or len(update.asks) != depth:
            raise ValueError(f"expected {depth} levels on each side of the book update")
        if previous is not None and update.received_ms < previous.received_ms:
            raise ValueError("expected book updates in recorded receipt order")
        if update.received_ms <= start_ms:
            has_opening_state = True
        elif has_opening_state and previous is not None:
            event_count += 1
            for index in range(depth):
                bid, ask = update.bids[index], update.asks[index]
                old_bid, old_ask = previous.bids[index], previous.asks[index]
                bid_size, ask_size = Fraction(bid.size), Fraction(ask.size)
                total_two_sided_size += bid_size + ask_size
                if bid.price >= old_bid.price:
                    sums[index] += bid_size
                if bid.price <= old_bid.price:
                    sums[index] -= Fraction(old_bid.size)
                if ask.price <= old_ask.price:
                    sums[index] -= ask_size
                if ask.price >= old_ask.price:
                    sums[index] += Fraction(old_ask.size)
        previous = update
    if event_count == 0:
        return None
    average_depth = total_two_sided_size / (2 * depth * event_count)
    return BookImbalance(tuple(value / average_depth for value in sums), approximate=approximate)


def order_flow_features(
    window: FlowWindow,
    *,
    as_of_ms: int,
    bbo: Iterable[BookUpdate],
    snapshots: Iterable[BookUpdate],
    trades: Iterable[SignedTrade],
) -> OrderFlowFeatures:
    _validate_receipt_ms(as_of_ms)
    cutoff_ms = as_of_ms - window.delay_ms
    start_ms = cutoff_ms - window.window_ms
    bbo_ofi = _book_imbalance(bbo, start_ms, cutoff_ms, depth=1, approximate=False)
    snapshot_ofi = _book_imbalance(snapshots, start_ms, cutoff_ms, depth=5, approximate=True)
    buy = sell = Fraction()
    unknown_side_count = 0
    for trade in trades:
        if not start_ms < trade.received_ms <= cutoff_ms:
            continue
        if trade.side == "B":
            buy += Fraction(trade.size)
        elif trade.side == "A":
            sell += Fraction(trade.size)
        else:
            unknown_side_count += 1
    total = buy + sell
    tfi = (buy - sell) / total if total else None
    return OrderFlowFeatures(bbo_ofi, snapshot_ofi, tfi, unknown_side_count)
