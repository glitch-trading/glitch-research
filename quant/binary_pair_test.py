from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction as Q
from subprocess import check_output
from sys import executable

import pytest

from quant.binary_pair import Ask, Book, Market, PairPolicy, evaluate_pair

MARKET = Market("a", "fixture-feed:terminal-60s:up-on-tie", 100_000, 1, Q(100), 2, Q(".05"), 1)
POLICY = PairPolicy(Q(5), Q(".01"), Q(6), Q(6), 500)


def books(price: str = ".45") -> tuple[Book, Book]:
    return (
        Book(MARKET, "up", 1000, 1001, (Ask(Q(price), Q(5)),)),
        Book(MARKET, "down", 1000, 1001, (Ask(Q(price), Q(5)),)),
    )


def test_nominal_discount_disappears_after_fees() -> None:
    report = evaluate_pair(*books(".49"), as_of_ms=1001, policy=POLICY)
    assert report.reason == "buffer"
    assert report.cost == Q("5.02496")


def test_walks_each_level_and_charges_its_own_fee() -> None:
    up, down = books()
    up = replace(up, asks=(Ask(Q(".4"), Q(2)), Ask(Q(".5"), Q(8))))
    report = evaluate_pair(up, down, as_of_ms=1001, policy=POLICY)
    assert (report.reason, report.cost, report.paired_floor) == ("conditional_pass", Q("4.67338"), Q(".32662"))
    assert report.one_leg_loss_cap == Q("2.3615")


@pytest.mark.parametrize(
    ("down", "reason"),
    [
        (replace(books()[1], received_ms=1002), "future_book"),
        (replace(books()[1], observed_ms=500), "stale_book"),
        (replace(books()[1], asks=()), "depth"),
        (replace(books()[1], market=replace(MARKET, rule_known_ms=None)), "unverified_rules"),
        (replace(books()[1], market=replace(MARKET, condition="b", strike_known_ms=1002)), "unverified_strikes"),
        (replace(books()[1], market=replace(MARKET, condition="b", strike=Q(99))), "unordered_strikes"),
        (replace(books()[1], market=replace(MARKET, condition="b", settlement_rule="other")), "incompatible_rules"),
        (replace(books()[1], market=replace(MARKET, condition="b", expires_ms=100_001)), "incompatible_rules"),
        (replace(books()[1], market=replace(MARKET, collateral_fee_rate=None)), "unverified_fees"),
        (replace(books()[1], market=replace(MARKET, fee_known_ms=1002)), "unverified_fees"),
        (replace(books()[1], market=replace(MARKET, expires_ms=1001)), "expired"),
    ],
)
def test_unavailable(down: Book, reason: str) -> None:
    assert evaluate_pair(books()[0], down, as_of_ms=1001, policy=POLICY).reason == reason


@pytest.mark.parametrize(
    ("policy", "reason"), [(replace(POLICY, cash=Q(4)), "cash"), (replace(POLICY, max_leg_loss=Q(2)), "leg_loss")]
)
def test_limits(policy: PairPolicy, reason: str) -> None:
    assert evaluate_pair(*books(), as_of_ms=1001, policy=policy).reason == reason


def test_dominance_with_distinct_verified_strikes() -> None:
    up, down = books()
    down = replace(down, market=replace(MARKET, condition="b", strike=Q(101), collateral_fee_rate=Q(".01")))
    report = evaluate_pair(up, down, as_of_ms=1001, policy=POLICY)
    assert (report.reason, report.cost, report.payout_floor) == ("conditional_pass", Q("4.57426"), Q(5))


def test_cli_exposes_frozen_synthetic_cases() -> None:
    result = json.loads(check_output([executable, "-m", "quant.binary_pair"]))
    assert result["provenance"] == "synthetic"
    assert result["atomic"] is False and result["live_eligible"] is False
    assert [row["reason"] for row in result["cases"]] == [
        "buffer",
        "conditional_pass",
        "conditional_pass",
        "unverified_strikes",
    ]
