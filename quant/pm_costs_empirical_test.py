from __future__ import annotations

from dataclasses import replace
from decimal import Decimal as D
from fractions import Fraction

import pytest

from quant.pm_costs_empirical import Declaration, Fill, Quote, SignedFill, classify, summarize, summarize_archived


@pytest.fixture
def fill() -> Fill:
    prior = Quote("up", 990, D(".48"), D(".52"), D(".01"))
    later = Quote("up", 1090, D(".49"), D(".53"), D(".01"))
    return Fill("1", "m", "up", "BTC", 3000, 1000, "buy", D(".52"), D("1"), "maker-a", prior, later)


@pytest.fixture
def declaration() -> Declaration:
    return Declaration(100, 25, (D(".1"), D(".9")), (1000,))


def test_signed_spreads_and_weighted_identity(fill: Fill, declaration: Declaration) -> None:
    sell = replace(fill, fill_id="2", side="sell", price=D(".45"), shares=D("3"), maker_address="maker-b")
    report = summarize((fill, sell), declaration)
    (row,) = report.spreads
    assert row.fill_count == 2
    assert row.shares == D("4")
    assert row.key.price_bucket == 1
    assert row.key.expiry_bucket == 1
    assert row.equal_fill.effective_half_spread == D(".035")
    assert row.equal_fill.realized_half_spread == D(".035")
    assert row.equal_fill.lagged_midpoint_impact == 0
    assert row.share_volume.effective_half_spread == D(".0425")
    assert row.share_volume.realized_half_spread == D(".0475")
    assert row.share_volume.lagged_midpoint_impact == D("-.005")
    for result in (row.equal_fill, row.share_volume):
        assert result.effective_half_spread == result.realized_half_spread + result.lagged_midpoint_impact
    (concentration,) = report.maker_concentration
    assert concentration.address_hhi == Fraction(5, 8)


def test_concentration_accumulates_addresses_and_separates_utc_days(fill: Fill, declaration: Declaration) -> None:
    same_maker = replace(fill, fill_id="2", shares=D("2"))
    other_maker = replace(fill, fill_id="3", maker_address="maker-b", shares=D("2"))
    later = replace(
        other_maker,
        fill_id="4",
        time_ms=86_401_000,
        expiry_ms=86_403_000,
        prior=replace(fill.prior, time_ms=86_400_990),
        lagged=replace(fill.lagged, time_ms=86_401_090),
    )
    report = summarize((later, other_maker, same_maker, fill), declaration)
    assert [(row.utc_day, row.address_hhi) for row in report.maker_concentration] == [
        (0, Fraction(13, 25)),
        (1, Fraction(1)),
    ]


def test_rejects_duplicate_fill(fill: Fill, declaration: Declaration) -> None:
    with pytest.raises(ValueError):
        summarize((fill, fill), declaration)


@pytest.mark.parametrize("time_ms", [1000, 974])
def test_rejects_noncausal_or_stale_prior_quote(fill: Fill, declaration: Declaration, time_ms: int) -> None:
    invalid = replace(fill, prior=replace(fill.prior, time_ms=time_ms))
    with pytest.raises(ValueError):
        summarize((invalid,), declaration)


def test_rejects_quote_from_another_token(fill: Fill, declaration: Declaration) -> None:
    with pytest.raises(ValueError):
        summarize((replace(fill, lagged=replace(fill.lagged, token="down")),), declaration)


def test_rejects_quote_at_lag_boundary(fill: Fill, declaration: Declaration) -> None:
    with pytest.raises(ValueError):
        summarize((replace(fill, lagged=replace(fill.lagged, time_ms=1100)),), declaration)


def test_rejects_horizon_at_expiry(fill: Fill, declaration: Declaration) -> None:
    with pytest.raises(ValueError):
        summarize((replace(fill, expiry_ms=1100),), declaration)


def test_rejects_nonpositive_weights(fill: Fill, declaration: Declaration) -> None:
    with pytest.raises(ValueError):
        summarize((replace(fill, shares=D("0")),), declaration)


def test_rejects_unordered_declaration(fill: Fill, declaration: Declaration) -> None:
    with pytest.raises(ValueError):
        summarize((fill,), replace(declaration, price_edges=(D(".9"), D(".1"))))


@pytest.mark.parametrize("tick", [".1", ".01", ".005", ".0025", ".001", ".0001"])
def test_accepts_upstream_ticks(tick: str) -> None:
    tick_size = D(tick)
    regime = classify(Quote("up", 990, D(".4"), D(".4") + tick_size, tick_size))
    assert regime.tick_size == tick_size
    assert regime.spread_ticks == 1
    assert regime.price_zone == "interior"


def test_classifies_tail_using_midpoint_and_preserves_spread_ticks() -> None:
    regime = classify(Quote("up", 990, D(".972"), D(".975"), D(".001")))
    assert (regime.price_zone, regime.spread_ticks) == ("upper_tail", 3)


@pytest.mark.parametrize(
    ("bid", "ask", "tick"),
    [(".48", ".52", ".02"), (".52", ".48", ".01"), (".481", ".52", ".01"), ("NaN", ".52", ".01")],
)
def test_rejects_invalid_book(bid: str, ask: str, tick: str) -> None:
    with pytest.raises(ValueError):
        classify(Quote("up", 990, D(bid), D(ask), D(tick)))


def test_repeating_mean_stays_exact_and_regimes_are_separate(fill: Fill, declaration: Declaration) -> None:
    second = replace(fill, fill_id="2", price=D(".50"))
    third = replace(second, fill_id="3")
    fine = replace(fill, fill_id="4", prior=replace(fill.prior, tick_size=D(".001")))
    report = summarize((fill, second, third, fine), declaration)
    fine_row, cent_row = report.spreads
    assert (fine_row.key.regime.spread_ticks, cent_row.key.regime.spread_ticks) == (40, 4)
    assert cent_row.equal_fill.effective_half_spread == Fraction(1, 150)
    assert cent_row.equal_fill.lagged_midpoint_impact == Fraction(1, 100)


@pytest.mark.parametrize("price", [D("Infinity"), D("0"), D("0.1000000000001")])
def test_rejects_out_of_domain_fill_price(fill: Fill, declaration: Declaration, price: D) -> None:
    with pytest.raises(ValueError):
        summarize((replace(fill, price=price),), declaration)


@pytest.fixture
def signed(fill: Fill) -> SignedFill:
    return SignedFill(
        fill.fill_id,
        fill.market,
        fill.token,
        fill.asset,
        fill.expiry_ms,
        fill.time_ms,
        fill.side,
        fill.price,
        fill.shares,
        fill.maker_address,
    )


def test_archive_join_matches_prepaired_accounting(fill: Fill, signed: SignedFill, declaration: Declaration) -> None:
    quotes = (
        replace(fill.lagged, time_ms=1101, bid=D(".25")),
        replace(fill.lagged, time_ms=1100, bid=D(".25")),
        fill.lagged,
        replace(fill.lagged, token="down", time_ms=1099, bid=D(".25")),
        replace(fill.prior, time_ms=1000, bid=D(".20")),
        replace(fill.prior, time_ms=989, bid=D(".20")),
        fill.prior,
    )
    assert summarize_archived((signed,), quotes, declaration) == summarize((fill,), declaration)


@pytest.mark.parametrize("cutoff", [990, 1090])
def test_archive_join_rejects_conflicting_selected_quotes(
    fill: Fill, signed: SignedFill, declaration: Declaration, cutoff: int
) -> None:
    selected = fill.prior if cutoff == 990 else fill.lagged
    with pytest.raises(ValueError):
        summarize_archived((signed,), (fill.prior, fill.lagged, replace(selected, bid=D(".21"))), declaration)


@pytest.mark.parametrize("lagged_time", [1000, 1074, 1100])
def test_archive_join_rejects_missing_or_stale_post_fill_book(
    fill: Fill, signed: SignedFill, declaration: Declaration, lagged_time: int
) -> None:
    with pytest.raises(ValueError):
        summarize_archived((signed,), (fill.prior, replace(fill.lagged, time_ms=lagged_time)), declaration)


def test_archive_join_rejects_missing_same_token_prior(
    fill: Fill, signed: SignedFill, declaration: Declaration
) -> None:
    with pytest.raises(ValueError):
        summarize_archived((signed,), (replace(fill.prior, token="down"), fill.lagged), declaration)


def test_archive_join_does_not_skip_newer_invalid_quotes(
    fill: Fill, signed: SignedFill, declaration: Declaration
) -> None:
    crossed = replace(fill.prior, time_ms=999, bid=D(".60"))
    with pytest.raises(ValueError):
        summarize_archived((signed,), (fill.prior, fill.lagged, crossed), declaration)


def test_archive_join_rejects_noninteger_quote_time(fill: Fill, signed: SignedFill, declaration: Declaration) -> None:
    with pytest.raises(ValueError):
        summarize_archived((signed,), (fill.prior, replace(fill.lagged, time_ms=True)), declaration)


def test_archive_join_rejects_missing_taker_token(fill: Fill, signed: SignedFill, declaration: Declaration) -> None:
    with pytest.raises(ValueError):
        summarize_archived((signed,), (), declaration)


def test_archive_join_rejects_noninteger_fill_time(fill: Fill, signed: SignedFill, declaration: Declaration) -> None:
    with pytest.raises(ValueError):
        summarize_archived((replace(signed, time_ms=True),), (fill.prior, fill.lagged), declaration)
