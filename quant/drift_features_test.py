from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import pytest

from quant import drift_features

HOUR = 3_600_000


def candle(day: int, hour: int, close: str) -> drift_features.HourBar:
    return drift_features.HourBar((24 * day + hour) * HOUR, Decimal("100"), Decimal(close))


def declaration() -> drift_features.HourDriftConfig:
    return drift_features.HourDriftConfig("BTC", "synthetic", 10 * 24 * HOUR)


def test_rejects_unknown_config_fields() -> None:
    with pytest.raises(TypeError):
        drift_features.HourDriftConfig("BTC", "synthetic", 10 * 24 * HOUR, retune=True)  # type: ignore[call-arg]


def test_rejects_non_decimal_price() -> None:
    with pytest.raises(ValueError):
        drift_features.HourBar(0, 100.0, Decimal("101"))  # type: ignore[arg-type]


def test_rejects_duplicate_bar() -> None:
    with pytest.raises(ValueError):
        drift_features.fit_hour_drift(declaration(), [candle(0, 1, "110")] * 2)


def test_rejects_bar_closing_at_cutoff() -> None:
    with pytest.raises(ValueError):
        drift_features.fit_hour_drift(declaration(), [candle(9, 23, "100")])


def test_sparse_hour_shrinks_more_than_dense_hour() -> None:
    bars = [candle(day, 1, close) for day, close in enumerate(("109", "111"))]
    bars += [candle(day, 2, close) for day, close in enumerate(("89", "91") * 4)]
    bars.append(candle(0, 3, "140"))
    fit = drift_features.fit_hour_drift(declaration(), bars)
    sparse, dense, singleton, unseen = fit.hours[1:5]
    assert 0 < sparse.weight < dense.weight < 1
    assert (singleton.weight, unseen.weight) == (Decimal(0), Decimal(0))
    assert (singleton.shrunk_return, unseen.shrunk_return) == (Decimal(0), Decimal(0))
    assert [sparse.count, dense.count, singleton.count, unseen.count] == [2, 8, 1, 0]


def test_signed_accounting_reconstructs_both_frozen_variants() -> None:
    bars = [candle(day, 1, close) for day, close in enumerate(("109", "111"))]
    bars += [candle(day, 2, close) for day, close in enumerate(("89", "91"))]
    config = replace(declaration(), source="hyperliquid_proxy")
    fit = drift_features.fit_hour_drift(config, bars)
    assert fit.config.source == "hyperliquid_proxy"
    assert [(trial.trial_id, trial.sign) for trial in fit.trials] == [
        ("utc-hour-eb-v1-positive", 1),
        ("utc-hour-eb-v1-negative", -1),
    ]
    positive, negative = fit.hours[1].signed_returns
    assert positive == fit.hours[1].shrunk_return > 0
    assert positive + negative == 0
    assert Decimal.from_float(float(positive)) == positive
    assert sum(hour.count for hour in fit.hours) == len(bars)


def test_noise_only_fit_collapses_to_zero() -> None:
    bars = [candle(day, hour, close) for day, close in enumerate(("90", "110")) for hour in (1, 2)]
    fit = drift_features.fit_hour_drift(declaration(), bars)
    assert fit.prior_variance == 0
    assert all(hour.shrunk_return == 0 for hour in fit.hours)


def test_rejects_insufficient_replicated_hours() -> None:
    with pytest.raises(ValueError):
        drift_features.fit_hour_drift(declaration(), [candle(0, 1, "110"), candle(1, 1, "90")])
