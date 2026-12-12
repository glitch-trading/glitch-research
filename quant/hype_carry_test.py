from __future__ import annotations

from dataclasses import replace

import pytest

from quant.hype_carry import HOURS, START, Observation, evaluate


def observations(rate: float) -> tuple[Observation, ...]:
    return tuple(Observation(START + hour * 3600, 25.0, 25.0, rate if hour else 0.0) for hour in range(HOURS + 1))


def test_reversal_exits_after_24_settlements_and_stays_flat() -> None:
    report = evaluate(observations(-0.001))
    assert report.exit_reason == "funding_reversal"
    assert report.exit_hour == 24
    assert report.net_pnl_usdc == pytest.approx(-0.0326 * 25 / 1.0024)
    assert report.history[-1] == replace(report.history[24], hour=HOURS, perp_maintenance_buffer_usdc=None)
    assert report.profitable_window_share == 0


def test_rejects_missing_hour() -> None:
    data = observations(0.001)
    with pytest.raises(ValueError):
        evaluate(data[:1] + data[2:])


def test_margin_breach_uses_separate_perp_account() -> None:
    data = observations(0.001)
    report = evaluate(data[:1] + (replace(data[1], spot=110, perp=110),) + data[2:])
    assert report.exit_reason == "margin_breach"
    assert report.margin_breaches == 1
    assert report.history[1].perp_maintenance_buffer_usdc is not None
    assert report.history[1].perp_maintenance_buffer_usdc < 0


def test_profitable_full_horizon() -> None:
    report = evaluate(observations(0.0001))
    assert report.exit_hour == HOURS
    assert report.profitable_window_share == 1
    assert report.bootstrap_pnl_90pct_usdc[0] > 0
    assert report.passed


def test_drawdown_duration_includes_unrecovered_idle_hours() -> None:
    report = evaluate(observations(-0.001))
    assert report.max_drawdown_hours == HOURS
    assert report.max_drawdown_usdc == pytest.approx(-report.net_pnl_usdc)


def test_rejects_nonfinite_mark_even_after_exit() -> None:
    data = observations(-0.001)
    with pytest.raises(ValueError):
        evaluate(data[:-1] + (replace(data[-1], spot=float("nan")),))
