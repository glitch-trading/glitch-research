from __future__ import annotations

from dataclasses import replace
from decimal import Decimal as D

import pytest

from quant.impact import Book, ImpactDeclaration, Level, evaluate


def book(time_ms: int, first_level: str = "2") -> Book:
    return Book(
        "polymarket",
        "fixture-token",
        time_ms,
        D("0.50"),
        (Level(D("0.51"), D(first_level)), Level(D("0.60"), D("3"))),
    )


def declaration() -> ImpactDeclaration:
    return ImpactDeclaration(
        "polymarket",
        "synthetic",
        (D(1), D(2), D(3), D(5)),
        D("0.95"),
        D("0.02"),
        D("0.45"),
        60,
        D(2),
        D("0.01"),
    )


def test_rejects_tranche_gap_below_minimum() -> None:
    with pytest.raises(ValueError):
        evaluate((book(1),), book(2), replace(declaration(), min_gap_s=59))


def test_rejects_mixed_sources() -> None:
    with pytest.raises(ValueError):
        evaluate((replace(book(1), source="hyperliquid_mechanism"),), book(2), declaration())


def test_rejects_snapshot_at_evaluation_time() -> None:
    with pytest.raises(ValueError):
        evaluate((book(2),), book(2), declaration())


def test_rejects_unknown_declaration_field() -> None:
    with pytest.raises(TypeError):
        replace(declaration(), max_slipage=D("0.1"))  # type: ignore[call-arg]


def test_rejects_size_above_clip_limit() -> None:
    with pytest.raises(ValueError):
        evaluate((book(1),), book(2), replace(declaration(), sizes=(D(6),)))


@pytest.mark.parametrize(
    ("max_slippage", "max_logit_move", "slippage_cap", "liquidity_cap"),
    [("0.02", "0.45", 2, 3), ("0.10", "0.24", 5, 1)],
)
def test_stricter_active_cap_binds(
    max_slippage: str, max_logit_move: str, slippage_cap: int, liquidity_cap: int
) -> None:
    declared = replace(declaration(), max_slippage=D(max_slippage), max_logit_move=D(max_logit_move))
    report = evaluate((book(1),), book(2), declared)
    assert (report.slippage_cap, report.liquidity_cap, report.clip_cap) == (
        D(slippage_cap),
        D(liquidity_cap),
        D(min(slippage_cap, liquidity_cap)),
    )
    assert report.trials[-1].slippage == D("0.064")


def test_recovers_lmsr_liquidity_from_marginal_prices() -> None:
    b = D(20)
    asks = tuple(Level(1 / (1 + (-D(shares) / b).exp()), D(1)) for shares in range(1, 6))
    report = evaluate((book(1),), replace(book(2), asks=asks), declaration())
    assert abs(report.b_eff - b) < D("1e-23")


def test_unfilled_replay_stays_in_quantile_and_ledger() -> None:
    report = evaluate((book(1, "1"), book(2)), book(3), declaration())
    assert [(trial.size, trial.unfilled, trial.slippage) for trial in report.trials] == [
        (D(1), 0, D("0.01")),
        (D(2), 0, D("0.055")),
        (D(3), 0, D("0.07")),
        (D(5), 1, None),
    ]
    assert report.clip_cap == D(1)
    assert report.declaration.source == "polymarket"
    assert report.declaration.provenance == "synthetic"


@pytest.mark.parametrize(("rho", "seconds"), [("1", 60), ("0.03", 67)])
def test_resilience_can_only_lengthen_spacing(rho: str, seconds: int) -> None:
    report = evaluate((book(1),), book(2), replace(declaration(), rho_per_s=D(rho)))
    assert report.gap_s == seconds
