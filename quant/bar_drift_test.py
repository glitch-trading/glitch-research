from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest

from quant.bar_drift import BAR_DRIFT_TRIALS, VolumeBar, bar_drift
from quant.momentum_drift import Close, MomentumConfig

_BAR_MS = 300_000
_CONFIG = MomentumConfig("BTC", "synthetic", 13 * _BAR_MS + 1)


@pytest.fixture
def bars() -> tuple[VolumeBar, ...]:
    return tuple(
        VolumeBar(
            Close(index * _BAR_MS, index * _BAR_MS, Decimal(99 + index)),
            Decimal("0.3") if index == 13 else Decimal("0.1"),
            index * _BAR_MS,
        )
        for index in range(1, 14)
    )


def test_declares_both_signs_for_each_feature_before_computation() -> None:
    assert {(trial.feature, trial.lookback_bars, trial.sign) for trial in BAR_DRIFT_TRIALS} == {
        (feature, lookback, sign)
        for feature in ("return", "bar-sign", "volume-interaction")
        for lookback in ((1,) if feature == "bar-sign" else (1, 3, 6, 12))
        for sign in (-1, 1)
    }
    assert len({trial.trial_id for trial in BAR_DRIFT_TRIALS}) == len(BAR_DRIFT_TRIALS) == 18


def test_reports_exact_signed_returns_and_volume_interactions(bars: tuple[VolumeBar, ...]) -> None:
    report = bar_drift(_CONFIG, bars)
    assert report.config.source == "synthetic"
    assert report.float_statistics == ()
    assert tuple(estimate.trial for estimate in report.estimates) == BAR_DRIFT_TRIALS
    values = {(e.trial.feature, e.trial.lookback_bars, e.trial.sign): e.value for e in report.estimates}
    for lookback in (1, 3, 6, 12):
        expected = Fraction(lookback, 112 - lookback)
        for sign in (-1, 1):
            assert values["return", lookback, sign] == sign * expected
            assert values["volume-interaction", lookback, sign] == sign * 3 * expected
    assert values["bar-sign", 1, 1] == 1
    assert values["bar-sign", 1, -1] == -1


@pytest.mark.parametrize(("price", "sign"), [("111", 0), ("110", -1)])
def test_bar_sign_handles_flat_and_falling_closes(bars: tuple[VolumeBar, ...], price: str, sign: int) -> None:
    last = replace(bars[-1], close=replace(bars[-1].close, price=Decimal(price)))
    report = bar_drift(_CONFIG, (*bars[:-1], last))
    assert [e.value for e in report.estimates if e.trial.feature == "bar-sign"] == [sign, -sign]


@pytest.mark.parametrize("volume", ["NaN", "Infinity", "-1"])
def test_volume_bar_rejects_bad_decimal_volume(volume: str) -> None:
    with pytest.raises(ValueError):
        VolumeBar(Close(0, 0, Decimal(1)), Decimal(volume), 0)


def test_rejects_gap_or_duplicate(bars: tuple[VolumeBar, ...]) -> None:
    with pytest.raises(ValueError):
        bar_drift(_CONFIG, (*bars[:2], bars[1], *bars[3:]))


def test_rejects_missing_bar(bars: tuple[VolumeBar, ...]) -> None:
    with pytest.raises(ValueError):
        bar_drift(_CONFIG, bars[1:])


def test_rejects_stale_window(bars: tuple[VolumeBar, ...]) -> None:
    with pytest.raises(ValueError):
        bar_drift(replace(_CONFIG, cutoff_ms=_CONFIG.cutoff_ms + _BAR_MS), bars)


def test_rejects_historical_bar_available_at_cutoff(bars: tuple[VolumeBar, ...]) -> None:
    first = replace(bars[0], close=replace(bars[0].close, available_ms=_CONFIG.cutoff_ms))
    with pytest.raises(ValueError):
        bar_drift(_CONFIG, (first, *bars[1:]))


def test_rejects_zero_baseline_volume(bars: tuple[VolumeBar, ...]) -> None:
    with pytest.raises(ValueError):
        bar_drift(_CONFIG, (*[replace(bar, base_volume=Decimal(0)) for bar in bars[:-1]], bars[-1]))


def test_accepts_zero_current_volume(bars: tuple[VolumeBar, ...]) -> None:
    report = bar_drift(_CONFIG, (*bars[:-1], replace(bars[-1], base_volume=Decimal(0))))
    assert [e.value for e in report.estimates if e.trial.feature == "volume-interaction"] == [0] * 8


def test_rejects_volume_reported_before_bar_closes(bars: tuple[VolumeBar, ...]) -> None:
    with pytest.raises(ValueError):
        replace(bars[-1], volume_available_ms=bars[-1].close.close_ms - 1)


def test_rejects_volume_available_at_cutoff(bars: tuple[VolumeBar, ...]) -> None:
    last = replace(bars[-1], volume_available_ms=_CONFIG.cutoff_ms)
    with pytest.raises(ValueError):
        bar_drift(_CONFIG, (*bars[:-1], last))
