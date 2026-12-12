from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from math import ceil
from typing import Literal

from quant._json import milliseconds

type Side = Literal["up", "down"]
type Reason = Literal[
    "conditional_pass",
    "buffer",
    "cash",
    "leg_loss",
    "depth",
    "expired",
    "future_book",
    "stale_book",
    "unverified_rules",
    "incompatible_rules",
    "unverified_strikes",
    "unordered_strikes",
    "unverified_fees",
]

FEE_SCALE = 100_000


@dataclass(frozen=True)
class Ask:
    price: Fraction
    shares: Fraction

    def __post_init__(self) -> None:
        if not isinstance(self.price, Fraction) or not 0 < self.price < 1:
            raise ValueError("expected exact ask price in (0, 1)")
        if not isinstance(self.shares, Fraction) or self.shares <= 0:
            raise ValueError("expected positive exact ask size")


@dataclass(frozen=True)
class Market:
    condition: str
    settlement_rule: str
    expires_ms: int
    rule_known_ms: int | None
    strike: Fraction | None
    strike_known_ms: int | None
    collateral_fee_rate: Fraction | None
    fee_known_ms: int | None

    def __post_init__(self) -> None:
        if not self.condition.strip() or not self.settlement_rule.strip() or not milliseconds(self.expires_ms):
            raise ValueError("expected a condition, settlement rule and positive expiry")
        for timestamp in (self.rule_known_ms, self.strike_known_ms, self.fee_known_ms):
            if timestamp is not None:
                milliseconds(timestamp)
        if self.strike is not None and (not isinstance(self.strike, Fraction) or self.strike <= 0):
            raise ValueError("expected a positive exact strike")
        if self.collateral_fee_rate is not None and (
            not isinstance(self.collateral_fee_rate, Fraction) or not 0 <= self.collateral_fee_rate <= 1
        ):
            raise ValueError("expected an exact collateral fee rate in [0, 1]")


@dataclass(frozen=True)
class Book:
    market: Market
    side: Side
    observed_ms: int
    received_ms: int
    asks: tuple[Ask, ...]

    def __post_init__(self) -> None:
        if self.side not in ("up", "down"):
            raise ValueError("expected Up or Down book")
        if milliseconds(self.observed_ms) > milliseconds(self.received_ms):
            raise ValueError("book receipt precedes observation")
        if any(left.price > right.price for left, right in zip(self.asks, self.asks[1:])):
            raise ValueError("expected asks in increasing price order")


@dataclass(frozen=True)
class PairPolicy:
    shares: Fraction
    buffer: Fraction
    cash: Fraction
    max_leg_loss: Fraction
    max_age_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.shares, Fraction) or self.shares <= 0:
            raise ValueError("expected positive exact shares per leg")
        if any(not isinstance(value, Fraction) or value < 0 for value in (self.buffer, self.cash, self.max_leg_loss)):
            raise ValueError("expected nonnegative exact buffer, cash and one-leg loss limit")
        if not milliseconds(self.max_age_ms):
            raise ValueError("expected positive book age limit")


@dataclass(frozen=True)
class PairResult:
    reason: Reason
    cost: Fraction | None = None
    payout_floor: Fraction | None = None
    paired_floor: Fraction | None = None
    one_leg_loss_cap: Fraction | None = None


def _buy_cost(asks: tuple[Ask, ...], shares: Fraction, rate: Fraction) -> Fraction | None:
    remaining = shares
    cost = Fraction(0)
    for ask in asks:
        quantity = min(ask.shares, remaining)
        notional = quantity * ask.price
        fee = notional * rate * (1 - ask.price)
        cost += notional + Fraction(ceil(fee * FEE_SCALE), FEE_SCALE)
        remaining -= quantity
        if not remaining:
            return cost
    return None


def evaluate_pair(up: Book, down: Book, *, as_of_ms: int, policy: PairPolicy) -> PairResult:
    milliseconds(as_of_ms)
    if (up.side, down.side) != ("up", "down"):
        raise ValueError("expected Up then Down")
    first, second = up.market, down.market
    for book in (up, down):
        if book.received_ms > as_of_ms:
            return PairResult("future_book")
        if as_of_ms - book.observed_ms > policy.max_age_ms:
            return PairResult("stale_book")
        if book.market.expires_ms <= as_of_ms:
            return PairResult("expired")
        if book.market.rule_known_ms is None or book.market.rule_known_ms > as_of_ms:
            return PairResult("unverified_rules")
    if (first.settlement_rule, first.expires_ms) != (second.settlement_rule, second.expires_ms):
        return PairResult("incompatible_rules")
    if first.condition != second.condition:
        if any(m.strike is None or m.strike_known_ms is None or m.strike_known_ms > as_of_ms for m in (first, second)):
            return PairResult("unverified_strikes")
        assert first.strike is not None and second.strike is not None
        if first.strike >= second.strike:
            return PairResult("unordered_strikes")
    if any(m.fee_known_ms is None or m.fee_known_ms > as_of_ms for m in (first, second)):
        return PairResult("unverified_fees")
    if (
        first.collateral_fee_rate is None
        or second.collateral_fee_rate is None
        or (first.condition == second.condition and first.collateral_fee_rate != second.collateral_fee_rate)
    ):
        return PairResult("unverified_fees")
    up_cost = _buy_cost(up.asks, policy.shares, first.collateral_fee_rate)
    down_cost = _buy_cost(down.asks, policy.shares, second.collateral_fee_rate)
    if up_cost is None or down_cost is None:
        return PairResult("depth")
    total = up_cost + down_cost
    paired_floor = policy.shares - total
    leg_loss = max(up_cost, down_cost)
    reason: Reason = "conditional_pass"
    if total > policy.cash:
        reason = "cash"
    elif leg_loss > policy.max_leg_loss:
        reason = "leg_loss"
    elif paired_floor <= policy.buffer:
        reason = "buffer"
    return PairResult(reason, total, policy.shares, paired_floor, leg_loss)


def main() -> None:
    market = Market("a", "fixture-feed:terminal-60s:up-on-tie", 100_000, 1, Fraction(100), 2, Fraction(".05"), 1)
    policy = PairPolicy(Fraction(5), Fraction(".01"), Fraction(6), Fraction(6), 500)
    up = Book(market, "up", 1000, 1001, (Ask(Fraction(".45"), Fraction(5)),))
    down = replace(up, side="down")
    expensive = (Ask(Fraction(".49"), Fraction(5)),)
    higher = replace(market, condition="b", strike=Fraction(101), collateral_fee_rate=Fraction(".01"))
    cases = (
        ("fee_erases_discount", replace(up, asks=expensive), replace(down, asks=expensive)),
        ("discount_after_fees", up, down),
        ("ordered_thresholds", up, replace(down, market=higher)),
        ("strike_unavailable", up, replace(down, market=replace(higher, strike_known_ms=None))),
    )
    results = [
        {"case": name, **asdict(evaluate_pair(left, right, as_of_ms=1001, policy=policy))}
        for name, left, right in cases
    ]
    print(
        json.dumps(
            {
                "provenance": "synthetic",
                "atomic": False,
                "live_eligible": False,
                "fee_denomination": "collateral",
                "cases": results,
            },
            default=str,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
