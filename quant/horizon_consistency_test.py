from __future__ import annotations

from dataclasses import replace
from decimal import Decimal as D

import numpy as np
import pytest

from quant.horizon_consistency import (
    Case,
    Contract,
    Declaration,
    Estimate,
    Segment,
    Variant,
    evaluate,
)


def contract(start: int, end: int, strike: str) -> Contract:
    return Contract("BTC", "fixture-feed", "fixture-rule", start, end, 60, D(strike))


def case() -> Case:
    target = contract(0, 900, "1000")
    return Case(
        target,
        600,
        D("1000"),
        (Segment(contract(0, 300, "1000"), D("1008")), Segment(contract(300, 600, "1008"), D("1004"))),
        Estimate(target, 600, D("0.48")),
    )


def declaration(*thresholds: str) -> Declaration:
    return Declaration("synthetic", tuple(Variant(D("1"), D(threshold)) for threshold in thresholds))


@pytest.mark.parametrize(
    ("replacement", "failure"),
    [
        (contract(300, 600, "1007"), "strike_mismatch"),
        (replace(contract(300, 600, "1008"), window_s=30), "window_mismatch"),
        (contract(301, 600, "1008"), "segment_mismatch"),
        (replace(contract(300, 600, "1008"), feed="other-feed"), "window_mismatch"),
    ],
)
def test_rejects_mismatched_segment_definitions(replacement: Contract, failure: str) -> None:
    row = case()
    first, second = row.segments
    invalid = replace(second, contract=replacement)
    report = evaluate(declaration("0.02", "0.01"), (replace(row, segments=(first, invalid)),))
    assert [(trial.result, trial.failure) for trial in report.trials] == [(None, failure), (None, failure)]


def test_rejects_comparison_for_different_event() -> None:
    row = case()
    bad = replace(row.estimate, contract=replace(row.target, strike=D("1001")))
    assert evaluate(declaration("0.02"), (replace(row, estimate=bad),)).trials[0].failure == "estimate_mismatch"


def test_books_exact_diagnostic_gaps_against_each_declared_threshold() -> None:
    report = evaluate(declaration("0.02", "0.019999999999999999"), (case(),))
    results = [trial.result for trial in report.trials]
    assert all(result is not None and result.gap == D("0.02") for result in results)
    assert [result.above_cost for result in results if result is not None] == [False, True]
    assert report.purpose == "diagnostic_only"
    assert report.live_eligible is False


@pytest.mark.parametrize("end", [900, 14_400])
def test_conditional_probability_matches_simulated_twap(end: int) -> None:
    row = case()
    target = replace(row.target, end_s=end)
    row = replace(row, target=target, spot=D("1010"), estimate=Estimate(target, row.as_of_s, D("0.5")))
    result = evaluate(declaration("0.02"), (row,)).trials[0].result
    assert result is not None

    rng = np.random.default_rng(27)
    window_start = float(row.spot) + rng.normal(0, np.sqrt(end - row.as_of_s - 60), size=60_000)
    closing_integral = np.zeros_like(window_start)
    current = window_start
    for _ in range(60):
        following = current + rng.standard_normal(current.size)
        closing_integral += (current + following) / 2
        current = following
    simulated = float(np.mean(closing_integral / 60 >= float(target.strike)))
    assert float(result.implied_up) == pytest.approx(simulated, abs=0.007)


def test_same_close_orders_estimates_by_strike() -> None:
    long = case()
    short_target = contract(600, 900, "1004")
    short = Case(short_target, 600, long.spot, (), Estimate(short_target, 600, D("0.55")))
    report = evaluate(declaration("0.02"), (short, long))
    assert [(check.gap, check.above_cost) for check in report.ordering] == [(D("0.07"), True)]

    other_target = replace(short_target, start_s=900, end_s=1200)
    later = Case(other_target, 900, short.spot, (), Estimate(other_target, 900, D("0.55")))
    assert evaluate(declaration("0.02"), (long, later)).ordering == ()


def test_conversion_loss_is_recorded_for_the_declared_variant() -> None:
    variant = Variant(D("1.00000000000000000001"), D("0"))
    report = evaluate(Declaration("underlying_price_proxy", (variant,)), (case(),))
    assert [(trial.variant, trial.failure) for trial in report.trials] == [(variant, "arithmetic")]
    assert report.declaration.source == "underlying_price_proxy"


def test_same_close_rejects_conflicting_shared_twap() -> None:
    long = case()
    target = contract(600, 900, "1005")
    short = Case(target, 600, long.spot, (), Estimate(target, 600, D("0.55")))
    report = evaluate(declaration("0.02"), (short, long))
    assert [(check.gap, check.failure) for check in report.ordering] == [(None, "shared_strike_mismatch")]
