from __future__ import annotations

from dataclasses import replace
from decimal import Decimal as D
from decimal import localcontext
from fractions import Fraction
from typing import cast

import pytest

from quant.wash_filter import Fill, TakerSide, WashDeclaration, evaluate


def declaration() -> WashDeclaration:
    return WashDeclaration("market/outcome", 100, 200, D("100"), D(".01"))


def fill(fill_id: str, seller: str, buyer: str, shares: str, *, taker_sells: bool = False) -> Fill:
    maker, taker = (buyer, seller) if taker_sells else (seller, buyer)
    return Fill(fill_id, "market/outcome", 100, maker, taker, "sell" if taker_sells else "buy", D(shares))


@pytest.mark.parametrize("shares", [D("NaN"), D("0"), D("1e-19"), D("1e18"), cast(D, 1.0)])
def test_rejects_invalid_share_amounts(shares: D) -> None:
    with pytest.raises(ValueError):
        replace(fill("1", "a", "b", "1"), shares=shares)


@pytest.mark.parametrize(
    "maker,timestamp_ms,side", [(" ", 100, "buy"), ("a", -1, "buy"), ("a", 100, cast(TakerSide, "unknown"))]
)
def test_rejects_invalid_fill_metadata(maker: str, timestamp_ms: int, side: TakerSide) -> None:
    with pytest.raises(ValueError):
        Fill("1", "market/outcome", timestamp_ms, maker, "b", side, D("1"))


def test_rejects_unnormalized_fill_collection() -> None:
    with pytest.raises(ValueError):
        evaluate(declaration(), (cast(Fill, {}),))


@pytest.mark.parametrize(
    "row",
    [
        replace(fill("2", "b", "c", "1"), outcome_id="another"),
        replace(fill("2", "b", "c", "1"), timestamp_ms=200),
        fill("1", "b", "c", "1"),
    ],
)
def test_rejects_mixed_windows_or_duplicate_fills(row: Fill) -> None:
    with pytest.raises(ValueError):
        evaluate(declaration(), (fill("1", "a", "b", "1"), row))


@pytest.mark.parametrize(
    "end_ms,min_shares,net_fraction", [(100, D("100"), D(".01")), (200, D("0"), D(".01")), (200, D("100"), D("1"))]
)
def test_rejects_invalid_declarations(end_ms: int, min_shares: D, net_fraction: D) -> None:
    with pytest.raises(ValueError):
        WashDeclaration("market/outcome", 100, end_ms, min_shares, net_fraction)


@pytest.mark.parametrize("schema", [declaration(), fill("1", "a", "b", "1")])
def test_rejects_unknown_fields(schema: Fill | WashDeclaration) -> None:
    with pytest.raises(TypeError):
        replace(schema, extra=True)  # type: ignore[call-arg]


def test_reports_exact_filter_sensitivity_and_preserves_input_order() -> None:
    rows = (
        fill("open", "e", "f", "0.000000000000000001"),
        fill("cycle-3", "c", "a", "100"),
        fill("self", "D", "d", "5"),
        fill("cycle-1", "a", "b", "100", taker_sells=True),
        fill("cycle-2", "b", "c", "100"),
    )
    with localcontext() as context:
        context.prec = 2
        report = evaluate(declaration(), rows)
    baseline, filtered = report.trials
    assert (baseline.variant, filtered.variant) == ("filter_off", "filter_on")
    assert baseline.fills == rows
    assert filtered.fills == rows[:1]
    assert baseline.volume_shares == D("305.000000000000000001")
    assert filtered.volume_shares == D("0.000000000000000001")
    assert baseline.signed_taker_shares == D("105.000000000000000001")
    assert filtered.signed_taker_shares == D("0.000000000000000001")
    assert baseline.maker_volume_shares == (
        ("b", D("200")),
        ("c", D("100")),
        ("d", D("5")),
        ("e", D("0.000000000000000001")),
    )
    assert filtered.maker_volume_shares == (("e", D("0.000000000000000001")),)
    assert [(flag.fill_id, flag.reason) for flag in report.flags] == [
        ("cycle-3", "closed_cluster"),
        ("self", "self_counterparty"),
        ("cycle-1", "closed_cluster"),
        ("cycle-2", "closed_cluster"),
    ]
    with pytest.raises(TypeError):
        replace(report, extra=True)  # type: ignore[call-arg]


def test_retains_dense_market_maker_with_external_trading() -> None:
    rows = (
        fill("1", "m", "a", "100"),
        fill("2", "a", "m", "100"),
        fill("3", "m", "b", "100"),
        fill("4", "b", "m", "100"),
        fill("5", "a", "b", "100"),
        fill("6", "b", "a", "100"),
        fill("7", "m", "outside", "1"),
    )
    assert evaluate(declaration(), rows).trials[1].fills == rows


@pytest.mark.parametrize("outbound,inbound,flag_count", [("1", "1", 0), ("110", "100", 0), ("101", "100", 2)])
def test_applies_volume_floor_and_per_wallet_balance(outbound: str, inbound: str, flag_count: int) -> None:
    rows = (fill("1", "a", "b", outbound), fill("2", "b", "a", inbound))
    assert len(evaluate(declaration(), rows).flags) == flag_count


def test_empty_window_records_both_trial_failures() -> None:
    assert tuple(trial.failure for trial in evaluate(declaration(), ()).trials) == ("empty_window", "empty_window")


def test_filtered_empty_window_with_observed_fills_is_a_success() -> None:
    filtered = evaluate(declaration(), (fill("1", "a", "a", "1"),)).trials[1]
    assert (filtered.failure, filtered.volume_shares, filtered.maker_hhi) == (None, D("0"), None)


def test_recomputes_maker_hhi_from_each_trial_volume() -> None:
    rows = (
        fill("1", "a", "buyer", "1.25"),
        fill("2", "A", "other", "0.75"),
        fill("3", "b", "buyer", "1"),
        fill("4", "b", "B", "2"),
    )
    baseline, filtered = evaluate(declaration(), rows).trials
    assert (baseline.maker_hhi, filtered.maker_hhi) == (Fraction(13, 25), Fraction(5, 9))
