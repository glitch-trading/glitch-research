from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import pytest

from quant.binary_direction import Snapshot, fixture, replay
from quant.binary_pair import Ask


def test_replay_adds_equal_clips_only_as_edge_widens() -> None:
    terms, policy, rows = fixture()
    result = replay(terms, policy, rows)
    assert [row.reason for row in result] == ["paper_fill", "edge_not_wider", "paper_fill", "position_limit"]
    assert [row.position for row in result] == [5, 5, 10, 10]
    assert result[-1].worst_case_loss == Fraction("4.22016")


@pytest.mark.parametrize(
    ("decision_ms", "reason"),
    [
        (240_000, "terminal_window"),
        (300_000, "expired"),
        (1020, "stale_input"),
        (1000, "future_input"),
    ],
)
def test_timestamp_rejections(decision_ms: int, reason: str) -> None:
    terms, policy, (first, *_) = fixture()
    assert replay(terms, policy, (replace(first, decision_ms=decision_ms),))[0].reason == reason


def test_opening_strike_must_be_point_in_time() -> None:
    terms, policy, (first, *_) = fixture()
    market = replace(terms.market, strike_known_ms=1002)
    row = replace(first, book=replace(first.book, market=market))
    assert replay(replace(terms, market=market), policy, (row,))[0].reason == "unverified_strike"


def test_replay_cannot_reuse_filled_book() -> None:
    terms, policy, (first, *_) = fixture()
    assert replay(terms, policy, (first, replace(first, decision_ms=1002)))[1].reason == "reused_book"


@pytest.mark.parametrize(("cap", "reason"), [("cash", "cash_limit"), ("max_loss", "loss_limit")])
def test_caps_use_full_fee_inclusive_cost(cap: str, reason: str) -> None:
    terms, policy, (first, *_) = fixture()
    limit = Fraction("2.25")
    capped = replace(policy, cash=limit) if cap == "cash" else replace(policy, max_loss=limit)
    assert replay(terms, capped, (first,))[0].reason == reason


def test_depth_walk_charges_each_level() -> None:
    terms, policy, (first, *_) = fixture()
    book = replace(first.book, asks=(Ask(Fraction(".40"), Fraction(2)), Ask(Fraction(".45"), Fraction(3))))
    assert replay(terms, policy, (replace(first, book=book),))[0].clip_cost == Fraction("2.21113")


def test_unknown_fee_is_unavailable() -> None:
    terms, policy, (first, *_) = fixture()
    market = replace(terms.market, collateral_fee_rate=None)
    row = replace(first, book=replace(first.book, market=market))
    assert replay(replace(terms, market=market), policy, (row,))[0].reason == "unverified_fees"


def test_rejects_reordered_decisions() -> None:
    terms, policy, rows = fixture()
    with pytest.raises(ValueError):
        replay(terms, policy, tuple(reversed(rows)))


def test_later_book_cannot_change_earlier_decisions() -> None:
    terms, policy, rows = fixture()
    assert replay(terms, policy, rows)[:2] == replay(terms, policy, rows[:2])


def test_missing_rule_rejected() -> None:
    terms, policy, (first, *_) = fixture()
    market = replace(terms.market, rule_known_ms=None)
    row = replace(first, book=replace(first.book, market=market))
    assert replay(replace(terms, market=market), policy, (row,))[0].reason == "unverified_rule"


def test_uncertain_model_can_erase_positive_raw_edge() -> None:
    terms, policy, (first, *_) = fixture()
    assert replay(terms, replace(policy, probability_haircut=Fraction(1, 2)), (first,))[0].reason == "edge"


def test_refuses_large_perpetual_oracle_divergence() -> None:
    terms, policy, (first, *_) = fixture()
    row: Snapshot = replace(first, perpetual=replace(first.perpetual, price=Fraction(110)))
    assert replay(terms, policy, (row,))[0].reason == "basis"


def test_insufficient_depth_does_not_partially_fill() -> None:
    terms, policy, (first, *_) = fixture()
    book = replace(first.book, asks=(Ask(Fraction(".40"), Fraction(4)),))
    decision = replay(terms, policy, (replace(first, book=book),))[0]
    assert decision.reason == "depth"
    assert decision.position == decision.worst_case_loss == 0


def test_down_reflects_the_perpetual_displacement() -> None:
    terms, policy, (first, *_) = fixture()
    down = replace(
        first,
        book=replace(first.book, side="down"),
        perpetual=replace(first.perpetual, price=Fraction(99)),
        oracle=replace(first.oracle, price=Fraction("99.1")),
    )
    up_decision = replay(terms, policy, (first,))[0]
    assert replay(replace(terms, side="down"), policy, (down,))[0] == up_decision


@pytest.mark.parametrize("source", ["oracle", "perpetual"])
def test_each_reference_must_be_fresh(source: str) -> None:
    terms, policy, (first, *_) = fixture()
    if source == "oracle":
        row = replace(first, oracle=replace(first.oracle, observed_ms=990))
    else:
        row = replace(first, perpetual=replace(first.perpetual, observed_ms=990))
    assert replay(terms, policy, (row,))[0].reason == "stale_input"


def test_replay_does_not_mix_market_metadata_or_sides() -> None:
    terms, policy, (first, *_) = fixture()
    row = replace(first, book=replace(first.book, side="down"))
    assert replay(terms, policy, (row,))[0].reason == "contract_mismatch"
