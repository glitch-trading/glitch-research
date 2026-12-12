from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from random import Random

import pytest

from quant.lead_lag import LeadLagDeclaration, Tick, study_lead_lag


def declaration() -> LeadLagDeclaration:
    return LeadLagDeclaration(0, 1000, (-20, 0, 20, 40), (2000,), 2)


@pytest.mark.parametrize("lags", [(), (0, 0), (False, 20), (20, 0), (20,)])
def test_rejects_invalid_lag_grid(lags: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        replace(declaration(), lags_ms=lags)


def test_rejects_duplicate_observation_times() -> None:
    tick = Tick(1, 2, Decimal(100))
    with pytest.raises(ValueError):
        study_lead_lag(declaration(), btc=(tick, tick), eth=(), sol=())


def test_accounts_for_every_declared_trial_including_failures() -> None:
    report = study_lead_lag(declaration(), btc=(), eth=(), sol=())
    keys = {(t.target, t.clock, t.block, t.placebo_shift_ms, t.lag_ms) for t in report.trials}
    assert keys == {
        (target, clock, block, shift, lag)
        for target in ("ETH", "SOL")
        for clock in ("event", "receipt")
        for block in (0, 1)
        for shift in (0, 2000)
        for lag in declaration().lags_ms
    }
    assert len(report.trials) == len(keys)
    assert all(t.failure == "no_overlap" and t.score is None for t in report.trials)


def test_recovers_known_lag_on_asynchronous_samples_in_both_blocks() -> None:
    random = Random(42)
    walk = [1000]
    for _ in range(200):
        walk.append(walk[-1] + random.choice((-1, 1)))
    btc = tuple(Tick(i * 10, i * 10 + 3, Decimal(p)) for i, p in enumerate(walk) if i % 7 != 0)
    eth = tuple(Tick(i * 10 + 21, i * 10 + 24, Decimal(p)) for i, p in enumerate(walk) if i % 11 != 0)
    sol = tuple(Tick(i * 10 + 41, i * 10 + 44, Decimal(p)) for i, p in enumerate(walk) if i % 13 != 0)
    report = study_lead_lag(declaration(), btc=btc, eth=eth, sol=sol)
    for stability in report.stability:
        expected = 20 if stability.target == "ETH" else 40
        assert (stability.first_peak_ms, stability.next_peak_ms) == (expected, expected)
        assert stability.next_score_at_first_peak is not None


def test_touching_intervals_do_not_overlap() -> None:
    btc = (Tick(0, 0, Decimal(10)), Tick(10, 10, Decimal(11)))
    eth = (Tick(10, 10, Decimal(10)), Tick(20, 20, Decimal(12)))
    report = study_lead_lag(declaration(), btc=btc, eth=eth, sol=())
    zero = next(
        t
        for t in report.trials
        if (t.target, t.clock, t.block, t.placebo_shift_ms, t.lag_ms) == ("ETH", "event", 0, 0, 0)
    )
    assert (zero.overlapping_pairs, zero.failure) == (0, "no_overlap")


def test_covariance_normalizes_using_each_increment_once() -> None:
    btc = (Tick(0, 0, Decimal(10)), Tick(10, 10, Decimal(11)))
    eth = (Tick(0, 0, Decimal(10)), Tick(4, 4, Decimal(13)), Tick(10, 10, Decimal(17)))
    report = study_lead_lag(declaration(), btc=btc, eth=eth, sol=())
    zero = next(
        t
        for t in report.trials
        if (t.target, t.clock, t.block, t.placebo_shift_ms, t.lag_ms) == ("ETH", "event", 0, 0, 0)
    )
    assert (zero.overlapping_pairs, zero.score) == (2, Decimal.from_float(1.4))


@pytest.mark.parametrize("price", [Decimal("NaN"), Decimal("Infinity"), Decimal(0)])
def test_rejects_nonpositive_or_nonfinite_prices(price: Decimal) -> None:
    with pytest.raises(ValueError):
        Tick(0, 0, price)


def test_reports_zero_variation_separately_from_missing_overlap() -> None:
    btc = (Tick(0, 0, Decimal(10)), Tick(10, 10, Decimal(10)))
    eth = (Tick(0, 0, Decimal(10)), Tick(10, 10, Decimal(11)))
    report = study_lead_lag(declaration(), btc=btc, eth=eth, sol=())
    zero = next(
        t
        for t in report.trials
        if (t.target, t.clock, t.block, t.placebo_shift_ms, t.lag_ms) == ("ETH", "event", 0, 0, 0)
    )
    assert (zero.overlapping_pairs, zero.score, zero.failure) == (1, None, "zero_variation")


def test_timestamp_placebo_draws_from_the_displaced_window() -> None:
    spec = replace(declaration(), placebo_shifts_ms=(-1000,))
    btc = (Tick(0, 0, Decimal(10)), Tick(10, 10, Decimal(11)))
    eth = (Tick(1000, 1000, Decimal(10)), Tick(1010, 1010, Decimal(9)))
    report = study_lead_lag(spec, btc=btc, eth=eth, sol=())
    zero = next(
        t
        for t in report.trials
        if (t.target, t.clock, t.block, t.placebo_shift_ms, t.lag_ms) == ("ETH", "event", 0, -1000, 0)
    )
    assert zero.score == Decimal(-1)
