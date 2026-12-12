from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest

from quant.momentum_drift import (
    MOMENTUM_TRIALS,
    Close,
    Lookback,
    MomentumConfig,
    MomentumReport,
    ReturnScale,
    momentum_drift,
)

_END = 18_000_000
_BAR = 300_000
_CONFIG = MomentumConfig("BTC", "synthetic", _END + 1)
_CLOSE = Close(_END, _END, Decimal("102"))
_START = Close(_END - 12 * _BAR, _END - 12 * _BAR, Decimal("100"))
_SCALE = ReturnScale(12, _END, Decimal("0.03"))


@pytest.mark.parametrize(
    ("start", "end", "scale"),
    [
        (_START, replace(_CLOSE, close_ms=_END - _BAR), _SCALE),
        (replace(_START, close_ms=_START.close_ms + _BAR, available_ms=_START.available_ms + _BAR), _CLOSE, _SCALE),
        (replace(_START, available_ms=_END + 1), _CLOSE, _SCALE),
        (_START, replace(_CLOSE, available_ms=_END + 1), _SCALE),
        (_START, _CLOSE, replace(_SCALE, available_ms=_END + 1)),
        (_START, replace(_CLOSE, close_ms=_END + _BAR, available_ms=_END + _BAR), _SCALE),
    ],
)
def test_rejects_misaligned_or_unavailable_inputs(start: Close, end: Close, scale: ReturnScale) -> None:
    with pytest.raises(ValueError):
        momentum_drift(_CONFIG, start, end, scale)


@pytest.mark.parametrize("price", [Decimal("0"), Decimal("NaN")])
def test_rejects_invalid_price(price: Decimal) -> None:
    with pytest.raises(ValueError):
        replace(_CLOSE, price=price)


@pytest.mark.parametrize("sigma", [Decimal("0"), Decimal("-1"), Decimal("Infinity")])
def test_rejects_invalid_scale(sigma: Decimal) -> None:
    with pytest.raises(ValueError):
        replace(_SCALE, sigma=sigma)


def test_rejects_availability_before_close() -> None:
    with pytest.raises(ValueError):
        replace(_CLOSE, available_ms=_END - 1)


def test_rejects_unknown_config_field() -> None:
    with pytest.raises(TypeError):
        MomentumConfig("BTC", "synthetic", _END + 1, typo=True)  # type: ignore[call-arg]


def test_rejects_unknown_declaration_or_report_field() -> None:
    with pytest.raises(TypeError):
        replace(MOMENTUM_TRIALS[0], typo=True)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        MomentumReport(_CONFIG, _START, _CLOSE, _SCALE, Fraction(0), (), typo=True)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("lookback", "price", "sigma", "expected_return", "expected_offset"),
    [
        (12, Decimal("102"), Decimal("0.03"), Fraction(1, 50), Fraction(2, 3)),
        (48, Decimal("98"), Decimal("0.04"), Fraction(-1, 50), Fraction(-1, 2)),
        (12, Decimal("100"), Decimal("0.03"), Fraction(0), Fraction(0)),
    ],
)
def test_applies_both_declared_coefficients_exactly(
    lookback: Lookback, price: Decimal, sigma: Decimal, expected_return: Fraction, expected_offset: Fraction
) -> None:
    start_ms = _END - lookback * _BAR
    report = momentum_drift(
        _CONFIG,
        Close(start_ms, start_ms, Decimal("100")),
        replace(_CLOSE, price=price),
        ReturnScale(lookback, _END, sigma),
    )

    assert report.trailing_return == expected_return
    assert tuple(estimate.logit_offset for estimate in report.estimates) == (expected_offset, -expected_offset)
    assert tuple(estimate.trial for estimate in report.estimates) == tuple(
        trial for trial in MOMENTUM_TRIALS if trial.lookback_bars == lookback
    )


def test_declares_four_distinct_trials() -> None:
    assert {(trial.lookback_bars, trial.coefficient) for trial in MOMENTUM_TRIALS} == {
        (12, 1),
        (12, -1),
        (48, 1),
        (48, -1),
    }
    assert len({trial.trial_id for trial in MOMENTUM_TRIALS}) == len(MOMENTUM_TRIALS) == 4


@pytest.mark.parametrize("cutoff", [0, True])
def test_rejects_invalid_cutoff(cutoff: int) -> None:
    with pytest.raises(ValueError):
        replace(_CONFIG, cutoff_ms=cutoff)


def test_rejects_unlabelled_source() -> None:
    with pytest.raises(ValueError):
        replace(_CONFIG, source="settlement")  # type: ignore[arg-type]


def test_rejects_unsupported_asset() -> None:
    with pytest.raises(ValueError):
        replace(_CONFIG, asset="other")  # type: ignore[arg-type]


def test_rejects_unaligned_close() -> None:
    with pytest.raises(ValueError):
        replace(_CLOSE, close_ms=_END - 1)


def test_rejects_undeclared_fifteen_minute_lookback() -> None:
    with pytest.raises(ValueError):
        replace(_SCALE, lookback_bars=3)  # type: ignore[arg-type]


def test_rejects_invalid_scale_availability() -> None:
    with pytest.raises(ValueError):
        replace(_SCALE, available_ms=-1)


def test_rejects_close_at_cutoff() -> None:
    with pytest.raises(ValueError):
        momentum_drift(replace(_CONFIG, cutoff_ms=_END), _START, _CLOSE, _SCALE)
