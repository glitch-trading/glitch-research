from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from typing import cast

import pytest

from quant.regimes import Declaration, Report, evaluate, jump_signals
from quant.volatility import Close


DECLARATION = Declaration(
    asset="BTC", price_role="synthetic", evaluation_start=0, lookback_returns=8, thresholds=(6.0, 100.0)
)


def closes(prices: list[int]) -> tuple[Close, ...]:
    return tuple(Close(index * 60, Decimal(price)) for index, price in enumerate(prices))


def test_rejects_duplicate_thresholds() -> None:
    with pytest.raises(ValueError):
        replace(DECLARATION, thresholds=(6.0, 6.0))


def test_rejects_unknown_declaration_field() -> None:
    with pytest.raises(TypeError):
        cast(Callable[..., Declaration], replace)(DECLARATION, future_prices=())


def test_rejects_missing_minute() -> None:
    rows = closes([100, 101, 102])
    with pytest.raises(ValueError):
        evaluate(DECLARATION, (rows[0], rows[2]))


def test_reports_gate_accounting_on_matched_rows() -> None:
    rows = closes([100, 101] * 5 + [125, 126])
    jump_trial, high_threshold = evaluate(DECLARATION, rows).trials
    assert (jump_trial.eligible, jump_trial.kept, jump_trial.skipped, jump_trial.unavailable) == (2, 1, 1, 0)
    assert jump_trial.unfiltered_mean == (Fraction(24, 101) + Fraction(1, 125)) / 2
    assert jump_trial.kept_mean == Fraction(24, 101)
    assert jump_trial.skipped_mean == Fraction(1, 125)
    assert high_threshold.unfiltered_mean == jump_trial.unfiltered_mean
    assert (high_threshold.kept, high_threshold.skipped, high_threshold.status) == (2, 0, "single_group")


def test_retains_unavailable_trial() -> None:
    trial, _ = evaluate(DECLARATION, closes([100] * 10 + [125])).trials
    assert (trial.eligible, trial.kept, trial.skipped, trial.unavailable, trial.status) == (
        1,
        0,
        0,
        1,
        "no_scored_rows",
    )


@pytest.mark.parametrize("jump_close", [75, 125])
def test_jump_uses_bipower_sigma_and_ignores_future_prices(jump_close: int) -> None:
    rows = closes([100, 101] * 5 + [jump_close, jump_close + 1, jump_close + 2])
    signal = jump_signals(DECLARATION, rows)[-3]
    assert signal == jump_signals(DECLARATION, rows[:-2])[-1]
    changed = (*rows[:-2], *[replace(row, price=row.price * 10) for row in rows[-2:]])
    assert signal == jump_signals(DECLARATION, changed)[-3]
    assert signal.jump_share is not None and signal.jump_share > 0.8
    sigma = signal.sigma(6.0)
    assert sigma == signal.bipower_sigma
    assert sigma is not None and sigma == Decimal.from_float(float(sigma))
    assert signal.sigma(100.0) == signal.realized_sigma
    assert sigma < signal.realized_sigma


def test_smooth_volatility_ramp_has_no_flags() -> None:
    rows = [Close(0, Decimal(100))]
    for index in range(1, 161):
        move = Decimal(160 + index) / 160000
        rows.append(Close(index * 60, rows[-1].price * (1 + (-1) ** index * move)))
    signals = jump_signals(DECLARATION, rows)
    assert len(signals) == 152
    assert all(signal.score is not None and signal.score < 6.0 for signal in signals)


def test_short_history_keeps_every_declared_trial() -> None:
    report = evaluate(DECLARATION, closes([100, 101]))
    assert tuple(trial.threshold for trial in report.trials) == DECLARATION.thresholds
    assert all(trial.eligible == 0 and trial.status == "no_scored_rows" for trial in report.trials)
    with pytest.raises(TypeError):
        cast(Callable[..., Report], replace)(report, undeclared=1)
