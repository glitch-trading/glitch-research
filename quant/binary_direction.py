from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import sqrt
from statistics import NormalDist

from quant._json import milliseconds
from quant.binary_pair import Ask, Book, Market, Side, buy_cost

RULE = "chainlink:arithmetic-terminal-twap:up-on-tie"


@dataclass(frozen=True)
class Contract:
    market: Market
    side: Side
    opening_ms: int
    terminal_window_ms: int

    def __post_init__(self) -> None:
        if self.side not in ("up", "down"):
            raise ValueError("expected Up or Down")
        if not 0 < milliseconds(self.terminal_window_ms) < self.market.expires_ms - milliseconds(self.opening_ms):
            raise ValueError("expected a positive terminal window shorter than the contract")


@dataclass(frozen=True)
class Price:
    price: Fraction
    observed_ms: int
    received_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.price, Fraction) or self.price <= 0:
            raise ValueError("expected a positive exact price")
        if milliseconds(self.observed_ms) > milliseconds(self.received_ms):
            raise ValueError("price receipt precedes observation")


@dataclass(frozen=True)
class Snapshot:
    decision_ms: int
    book: Book
    oracle: Price
    perpetual: Price

    def __post_init__(self) -> None:
        milliseconds(self.decision_ms)


@dataclass(frozen=True)
class Policy:
    clip: Fraction
    max_position: Fraction
    cash: Fraction
    max_loss: Fraction
    min_edge: Fraction
    max_age_ms: int
    basis_allowance: Fraction
    sigma_low: Fraction
    sigma_high: Fraction
    probability_haircut: Fraction

    def __post_init__(self) -> None:
        amounts = (
            self.clip,
            self.max_position,
            self.cash,
            self.max_loss,
            self.min_edge,
            self.basis_allowance,
            self.sigma_low,
            self.sigma_high,
            self.probability_haircut,
        )
        if any(not isinstance(value, Fraction) or value < 0 for value in amounts):
            raise ValueError("expected nonnegative exact policy amounts")
        if not self.clip or not 0 < self.sigma_low <= self.sigma_high or not milliseconds(self.max_age_ms):
            raise ValueError("expected positive clip, ordered volatility bounds and positive input age limit")
        if self.min_edge >= 1 or self.probability_haircut >= 1:
            raise ValueError("expected edge and probability haircut below one")


@dataclass(frozen=True)
class Decision:
    decision_ms: int
    reason: str
    position: Fraction
    worst_case_loss: Fraction
    clip_cost: Fraction | None = None
    probability_low: Fraction | None = None
    edge: Fraction | None = None


def _unavailable(contract: Contract, policy: Policy, row: Snapshot) -> str | None:
    market = contract.market
    now = row.decision_ms
    if row.book.market != market or row.book.side != contract.side:
        return "contract_mismatch"
    if now < contract.opening_ms:
        return "before_open"
    if now >= market.expires_ms:
        return "expired"
    if market.settlement_rule != RULE or market.rule_known_ms is None or market.rule_known_ms > now:
        return "unverified_rule"
    if (
        market.strike is None
        or market.strike_known_ms is None
        or not contract.opening_ms <= market.strike_known_ms <= now
    ):
        return "unverified_strike"
    if now >= market.expires_ms - contract.terminal_window_ms:
        return "terminal_window"
    if market.collateral_fee_rate is None or market.fee_known_ms is None or market.fee_known_ms > now:
        return "unverified_fees"
    inputs = (row.book, row.oracle, row.perpetual)
    if any(item.received_ms > now for item in inputs):
        return "future_input"
    if any(now - item.observed_ms > policy.max_age_ms for item in inputs):
        return "stale_input"
    if abs(row.perpetual.price - row.oracle.price) > policy.basis_allowance:
        return "basis"
    return None


def _probability(contract: Contract, policy: Policy, row: Snapshot, strike: Fraction) -> Fraction:
    direction = 1 if contract.side == "up" else -1
    displacement = direction * (row.perpetual.price - strike) - policy.basis_allowance
    sigma = policy.sigma_high if displacement >= 0 else policy.sigma_low

    lead_ms = contract.market.expires_ms - row.decision_ms - contract.terminal_window_ms
    effective_seconds = (lead_ms + Fraction(contract.terminal_window_ms, 3)) / 1000
    z = float(displacement / sigma) / sqrt(float(effective_seconds))
    return max(Fraction(0), Fraction(str(NormalDist().cdf(z))) - policy.probability_haircut)


def replay(contract: Contract, policy: Policy, rows: tuple[Snapshot, ...]) -> tuple[Decision, ...]:
    if any(left.decision_ms >= right.decision_ms for left, right in zip(rows, rows[1:])):
        raise ValueError("expected strictly increasing decision times")
    position = spent = Fraction(0)
    previous_edge = policy.min_edge
    last_filled_book_ms = -1
    decisions: list[Decision] = []
    for row in rows:
        reason = _unavailable(contract, policy, row)
        if reason is None and row.book.observed_ms <= last_filled_book_ms:
            reason = "reused_book"
        if reason is not None:
            decisions.append(Decision(row.decision_ms, reason, position, spent))
            continue
        rate, strike = contract.market.collateral_fee_rate, contract.market.strike
        assert rate is not None and strike is not None
        cost = buy_cost(row.book.asks, policy.clip, rate)
        if cost is None:
            decisions.append(Decision(row.decision_ms, "depth", position, spent))
            continue
        probability = _probability(contract, policy, row, strike)
        edge = probability - cost / policy.clip
        if edge <= policy.min_edge:
            reason = "edge"
        elif edge <= previous_edge:
            reason = "edge_not_wider"
        elif position + policy.clip > policy.max_position:
            reason = "position_limit"
        elif spent + cost > policy.cash:
            reason = "cash_limit"
        elif spent + cost > policy.max_loss:
            reason = "loss_limit"
        else:
            reason = "paper_fill"
            position += policy.clip
            spent += cost
            previous_edge = edge
            last_filled_book_ms = row.book.observed_ms
        decisions.append(Decision(row.decision_ms, reason, position, spent, cost, probability, edge))
    return tuple(decisions)


def fixture() -> tuple[Contract, Policy, tuple[Snapshot, ...]]:
    market = Market("synthetic", RULE, 300_000, 1, Fraction(100), 2, Fraction(".05"), 1)
    contract = Contract(market, "up", 0, 60_000)
    policy = Policy(
        Fraction(5),
        Fraction(10),
        Fraction(8),
        Fraction(5),
        Fraction(".02"),
        10,
        Fraction(".10"),
        Fraction(".08"),
        Fraction(".12"),
        Fraction(".05"),
    )
    rows = []
    for index, ask in enumerate((".45", ".46", ".37", ".30")):
        observed = 1000 + index * 1000
        received = observed + 1
        rows.append(
            Snapshot(
                received,
                Book(market, "up", observed, received, (Ask(Fraction(ask), Fraction(5)),)),
                Price(Fraction("100.9"), observed, received),
                Price(Fraction(101), observed, received),
            )
        )
    return contract, policy, tuple(rows)


def main() -> None:
    contract, policy, rows = fixture()
    print(
        json.dumps(
            {
                "provenance": "synthetic",
                "live_eligible": False,
                "fee_denomination": "collateral",
                "contract": asdict(contract),
                "policy": asdict(policy),
                "decisions": [asdict(row) for row in replay(contract, policy, rows)],
            },
            default=str,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
