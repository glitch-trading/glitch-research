from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from math import exp

import pytest

from quant.bar_drift import BAR_DRIFT_TRIALS, VolumeBar
from quant.bar_logistic import BarLogisticDeclaration, Forecast, SettledForecast, score_bar_drift
from quant.momentum_drift import Close, MomentumConfig

_BAR_MS = 300_000
_DECLARATION = BarLogisticDeclaration(Decimal("0.25"))


def forecast(index: int, rise: bool, baseline: str = "0.5") -> Forecast:
    bars = tuple(
        VolumeBar(
            Close((index + lag) * _BAR_MS, (index + lag) * _BAR_MS, Decimal(110 if lag == 12 and rise else 100)),
            Decimal(1),
            (index + lag) * _BAR_MS,
        )
        for lag in range(13)
    )
    if not rise:
        last = replace(bars[-1], close=replace(bars[-1].close, price=Decimal(90)))
        bars = (*bars[:-1], last)
    return Forecast(MomentumConfig("BTC", "synthetic", bars[-1].close.close_ms + 1), bars, Decimal(baseline))


def training() -> tuple[SettledForecast, ...]:
    return (
        SettledForecast(forecast(1, True), 1, 16 * _BAR_MS),
        SettledForecast(forecast(5, False), 0, 20 * _BAR_MS),
    )


def test_rejects_nonpositive_penalty() -> None:
    with pytest.raises(ValueError):
        BarLogisticDeclaration(Decimal(0))


def test_rejects_endpoint_probability() -> None:
    with pytest.raises(ValueError):
        forecast(20, True, "1")


def test_rejects_unavailable_feature() -> None:
    target = forecast(20, True)
    last = replace(target.bars[-1], volume_available_ms=target.config.cutoff_ms)
    with pytest.raises(ValueError):
        score_bar_drift(_DECLARATION, training(), replace(target, bars=(*target.bars[:-1], last)))


def test_records_every_trial_when_label_is_unavailable_at_forecast() -> None:
    target = forecast(20, True)
    first, second = training()
    report = score_bar_drift(_DECLARATION, (first, replace(second, label_available_ms=target.config.cutoff_ms)), target)
    assert [(result.trial, result.failure, result.coefficient, result.probability) for result in report.trials] == [
        (trial, "unavailable_label", None, None) for trial in BAR_DRIFT_TRIALS
    ]


def test_rejects_mixed_assets() -> None:
    target = forecast(20, True)
    with pytest.raises(ValueError):
        score_bar_drift(_DECLARATION, training(), replace(target, config=replace(target.config, asset="ETH")))


def test_signed_ridge_stationarity_and_baseline_offset() -> None:
    report = score_bar_drift(_DECLARATION, training(), forecast(20, True, "0.4"))
    assert tuple(result.trial for result in report.trials) == BAR_DRIFT_TRIALS
    assert report.evidence == "synthetic"
    positive, negative = [result for result in report.trials if result.trial.feature == "bar-sign"]
    assert positive.coefficient is not None
    coefficient = float(positive.coefficient)
    assert coefficient * 0.25 == pytest.approx(1 / (1 + exp(coefficient)))
    assert float(positive.probability or 0) == pytest.approx(1 / (1 + 1.5 * exp(-coefficient)))
    assert negative.coefficient == 0
    assert negative.probability == Decimal("0.4")
    assert positive.coefficient == Decimal.from_float(coefficient)


def test_overflow_is_recorded_for_affected_trials_only() -> None:
    target = forecast(20, True)
    last = replace(target.bars[-1], base_volume=Decimal("1e400"))
    report = score_bar_drift(_DECLARATION, training(), replace(target, bars=(*target.bars[:-1], last)))
    assert [result.trial for result in report.trials if result.failure == "numeric_failure"] == [
        trial for trial in BAR_DRIFT_TRIALS if trial.feature == "volume-interaction"
    ]


def test_records_missing_outcome_class() -> None:
    report = score_bar_drift(_DECLARATION, training()[:1], forecast(20, True))
    assert [(result.trial, result.failure) for result in report.trials] == [
        (trial, "missing_outcome_class") for trial in BAR_DRIFT_TRIALS
    ]


def test_rejects_duplicate_training_cutoffs() -> None:
    first, _ = training()
    with pytest.raises(ValueError):
        score_bar_drift(_DECLARATION, (first, first), forecast(20, True))


def test_rejects_label_at_its_own_forecast() -> None:
    row, _ = training()
    with pytest.raises(ValueError):
        replace(row, label_available_ms=row.forecast.config.cutoff_ms)


def test_proxy_history_is_exploratory_and_reversed_labels_fit_negative_sign() -> None:
    rows = tuple(
        replace(
            row,
            forecast=replace(row.forecast, config=replace(row.forecast.config, source="candle_proxy")),
            outcome=1 - row.outcome,
        )
        for row in training()
    )
    target = forecast(20, True)
    target = replace(target, config=replace(target.config, source="candle_proxy"))
    report = score_bar_drift(_DECLARATION, rows, target)
    assert report.evidence == "exploratory"
    assert report.target.source == "candle_proxy"
    positive, negative = [result for result in report.trials if result.trial.feature == "bar-sign"]
    assert positive.probability == target.baseline
    assert negative.probability is not None and negative.probability < target.baseline
