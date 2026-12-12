from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal, localcontext
from fractions import Fraction
from random import Random

import pytest

from quant import uncertainty as u

D = Decimal


@pytest.mark.parametrize(
    ("bid", "ask", "cost", "expected"),
    [
        ("0.30", "0.40", "0.05", "up"),
        ("0.30", "0.45", "0.05", None),
        ("0.30", "0.46", "0.05", None),
        ("0.90", "0.95", "0.03", None),
        ("0.92", "0.95", "0.03", "down"),
    ],
)
def test_interval_entry_includes_spread_uncertainty_and_cost(
    bid: str, ask: str, cost: str, expected: str | None
) -> None:
    model = u.ProbabilityBounds(D("0.52"), D("0.85"), "split_conformal")
    market = u.market_interval(bid=D(bid), ask=D(ask), calibration_uncertainty=D("0.02"))
    assert u.interval_entry(model, market, up_cost=D(cost), down_cost=D(cost)) == expected


def test_rejects_crossed_market_and_invalid_cost() -> None:
    with pytest.raises(ValueError):
        u.market_interval(bid=D("0.6"), ask=D("0.5"), calibration_uncertainty=D("0.01"))
    model = u.ProbabilityBounds(D("0.5"), D("0.6"), "split_conformal")
    with pytest.raises(ValueError):
        u.interval_entry(model, u.Interval(D("0.2"), D("0.3")), up_cost=D("-0.01"), down_cost=D(0))


def test_split_finite_sample_rank_and_bound() -> None:
    prediction = u.predict(D("0.9"), (D("0.1"), D("0.2"), D("0.3"), D("0.4")), Fraction(2, 5), "split_conformal")
    assert prediction.labels == (1,)
    assert prediction.bounds == u.ProbabilityBounds(D("0.6"), D(1), "split_conformal")
    assert prediction.bounds.live_eligible is False
    assert u.predict(D("0.9"), (D("0.1"),), Fraction(1, 10), "split_conformal").labels == (0, 1)


def test_ties_and_empty_sets_do_not_produce_directional_bounds() -> None:
    for scores, alpha, labels in [
        ((D("0.5"),), Fraction(1, 2), (0, 1)),
        ((D("0.2"),), Fraction(1, 2), ()),
        ((D("0.5"),), Fraction(1), ()),
        ((D("0.5"),), Fraction(0), (0, 1)),
    ]:
        prediction = u.predict(D("0.5"), scores, alpha, "adaptive_conformal")
        assert prediction.labels == labels
        assert prediction.bounds == u.ProbabilityBounds(D(0), D(1), "adaptive_conformal")


def declaration() -> u.Declaration:
    return u.Declaration(
        (u.Variant("split_conformal", D("0.1"), 400, None), u.Variant("adaptive_conformal", D("0.1"), 400, D("0.03"))),
        block_size=500,
        coverage_tolerance=D("0.035"),
        data_role="synthetic",
    )


def observations(shift: bool) -> tuple[u.Observation, ...]:
    rng = Random(45)
    rows = []
    for index in range(4400):
        p = rng.randint(1, 999)
        outcome: u.Label = 1 if rng.randrange(1000) < (1000 - p if shift and index >= 2400 else p) else 0
        rows.append(u.Observation(2 * index, 2 * index + 1, D(p) / 1000, outcome))
    return tuple(rows)


def test_split_exchangeable_coverage_by_block() -> None:
    report = u.study(declaration(), observations(False))
    split = [trial for trial in report.trials if trial.variant.label == "split_conformal"]
    assert len(split) == 8
    assert all(trial.failure is None for trial in split)
    assert report.float_fields == ()


def test_adaptive_shift_coverage_and_failure_ledger() -> None:
    report = u.study(declaration(), observations(True))
    adaptive = [trial for trial in report.trials if trial.variant.label == "adaptive_conformal"]
    assert abs(Fraction(sum(trial.misses for trial in adaptive), 4000) - Fraction(1, 10)) <= Fraction(1, 100)
    assert all(trial.failure is None for trial in adaptive)
    split = [trial for trial in report.trials if trial.variant.label == "split_conformal"]
    assert [trial.failure for trial in split[4:]] == ["coverage_outside_tolerance"] * 4
    assert len(report.trials) == 16


def test_study_does_not_consume_unresolved_labels() -> None:
    rows = observations(False)
    first = u.Observation(0, 2, rows[0].probability, rows[0].outcome)
    with pytest.raises(ValueError):
        u.study(declaration(), (first, *rows[1:]))
    with pytest.raises(ValueError):
        u.study(declaration(), rows[:400])


@pytest.mark.parametrize(
    "construct",
    [
        lambda: u.Variant("adaptive_conformal", D("0.1"), 10, None),
        lambda: u.Variant("split_conformal", D("0.1"), 10, D("0.01")),
        lambda: u.Variant("split_conformal", D("NaN"), 10, None),
        lambda: u.Observation(1, 1, D("0.5"), 1),
    ],
)
def test_rejects_invalid_declarations_and_observations(construct: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        construct()


def test_prediction_to_entry_preserves_a_subcent_gap() -> None:
    with localcontext(prec=4):
        prediction = u.predict(D("0.90000000000000000000000000001"), (D("0.1"),), Fraction(1, 2), "split_conformal")
        assert prediction.bounds.lower == D("0.80000000000000000000000000001")
        market = u.market_interval(bid=D("0.7"), ask=D("0.77"), calibration_uncertainty=D("0.02"))
        assert u.interval_entry(prediction.bounds, market, up_cost=D("0.01"), down_cost=D("0.01")) == "up"


@pytest.mark.parametrize("cutoff", [3, 4])
def test_market_calibration_rejects_an_unavailable_window(cutoff: int) -> None:
    rows = (u.Observation(0, 1, D("0.5"), 0), u.Observation(3, 4, D("0.5"), 1))
    with pytest.raises(ValueError):
        u.estimate_market_uncertainty(u.MarketCalibration(2, D("0.1"), "synthetic"), rows, as_of_ms=cutoff)


def test_market_calibration_rejects_unordered_quotes() -> None:
    rows = (u.Observation(2, 3, D("0.5"), 0), u.Observation(0, 1, D("0.5"), 1))
    with pytest.raises(ValueError):
        u.estimate_market_uncertainty(u.MarketCalibration(1, D("0.1"), "synthetic"), rows, as_of_ms=4)


@pytest.mark.parametrize(("window", "alpha"), [(0, "0.1"), (1, "0"), (1, "1")])
def test_market_calibration_rejects_invalid_declarations(window: int, alpha: str) -> None:
    with pytest.raises(ValueError):
        u.MarketCalibration(window, D(alpha), "synthetic")


def test_market_calibration_half_width_changes_fee_adjusted_entry() -> None:
    warmup = u.Observation(0, 1, D(0), 1)
    window = tuple(u.Observation(2 * i, 2 * i + 1, D("0.45"), 1 if i % 2 else 0) for i in range(1, 101))
    future = u.Observation(202, 203, D(1), 0)
    with localcontext(prec=4):
        result = u.estimate_market_uncertainty(
            u.MarketCalibration(100, D("0.25"), "synthetic"), (warmup, *window, future), as_of_ms=202
        )
        assert result.mean_residual == Fraction(1, 20)
        assert result.half_width == D("0.15")
        assert result.float_fields == ()
        model = u.ProbabilityBounds(D("0.6"), D("0.8"), "split_conformal")
        for ask, expected in [(D("0.4399"), "up"), (D("0.44"), None)]:
            market = u.market_interval(bid=D("0.4"), ask=ask, calibration_uncertainty=result.half_width)
            assert u.interval_entry(model, market, up_cost=D("0.01"), down_cost=D("0.01")) == expected


def test_market_calibration_rounds_up_and_caps_the_half_width() -> None:
    rows = tuple(u.Observation(2 * i, 2 * i + 1, D("0.49999"), 1) for i in range(2))
    result = u.estimate_market_uncertainty(u.MarketCalibration(2, D("0.75"), "synthetic"), rows, as_of_ms=4)
    assert result.half_width == D("0.9083")
    result = u.estimate_market_uncertainty(u.MarketCalibration(2, D("0.1"), "synthetic"), rows, as_of_ms=4)
    assert result.half_width == D(1)
