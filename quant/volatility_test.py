from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from math import log, sqrt
from random import Random

import pytest

from quant.volatility import Close, Declaration, benchmark, forecasts


def series(prices: list[Decimal]) -> tuple[Close, ...]:
    return tuple(Close(index * 60, price) for index, price in enumerate(prices))


def test_rejects_missing_minute() -> None:
    with pytest.raises(ValueError):
        forecasts((Close(0, Decimal(100)), Close(120, Decimal(101))))


def test_benchmark_accounts_for_both_failed_trials() -> None:
    report = benchmark(Declaration("BTC", 1800, "synthetic"), series([Decimal(100)] * 33))
    assert [(trial.estimator, trial.failure) for trial in report.trials] == [
        ("trailing_rv", "nonpositive_forecast"),
        ("ewma", "nonpositive_forecast"),
    ]
    assert report.pairs == 2
    assert report.qlike_comparison is None


def test_known_seed_recursion_and_exact_sigma_units() -> None:
    closes = series([Decimal(100) * Decimal("1.01") ** index for index in range(31)] + [Decimal(145)])
    seed, updated = forecasts(closes)
    assert seed.trailing_rv == pytest.approx(0.0001)
    assert seed.ewma == pytest.approx(0.0001)
    shock = (145 / float(closes[30].price) - 1) ** 2
    assert updated.ewma == pytest.approx(0.94 * seed.ewma + 0.06 * shock)
    sigma = seed.sigma("ewma")
    assert float(sigma) == pytest.approx(float(closes[30].price) * 0.01 / sqrt(60))
    assert sigma == Decimal.from_float(float(sigma))


def test_forecast_prefixes_are_invariant() -> None:
    random = Random(48)
    closes = series([Decimal(random.randrange(99, 10200)) / 100 for _ in range(100)])
    full = forecasts(closes)
    for end in range(len(closes) + 1):
        assert forecasts(closes[:end]) == full[: max(0, end - 30)]


def test_zero_target_uses_next_minute_and_retains_loss() -> None:
    closes = series([Decimal(100 + index) for index in range(31)] + [Decimal(130)])
    forecast = forecasts(closes)[0]
    report = benchmark(Declaration("BTC", 1800, "synthetic"), closes)
    assert report.pairs == 1
    assert report.trials[0].qlike == pytest.approx(log(forecast.trailing_rv))
    assert report.trials[0].mse == pytest.approx(forecast.trailing_rv**2)


def test_paired_comparison_uses_common_origins() -> None:
    random = Random(35)
    closes = series([Decimal(10000 + random.randrange(100)) / 100 for _ in range(100)])
    report = benchmark(Declaration("ETH", 1860, "settlement_proxy"), closes)
    assert report.pairs == 68
    control, ewma = report.trials
    assert control.qlike is not None and ewma.qlike is not None
    comparison = report.qlike_comparison
    assert comparison is not None and comparison.interval_95 is not None
    assert comparison.mean_difference == pytest.approx(ewma.qlike - control.qlike)
    assert comparison.interval_95[0] < comparison.mean_difference < comparison.interval_95[1]


def test_short_series_retains_declared_trials() -> None:
    report = benchmark(Declaration("SOL", 1800, "synthetic"), ())
    assert [trial.failure for trial in report.trials] == ["no_scored_forecasts", "no_scored_forecasts"]


def test_declaration_rejects_unknown_fields() -> None:
    declaration = Declaration("BTC", 1800, "synthetic")
    with pytest.raises(TypeError):
        replace(declaration, decay=0.5)  # type: ignore[call-arg]
