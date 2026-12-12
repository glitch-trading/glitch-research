from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest

from quant.bar_drift import BAR_DRIFT_TRIALS
from quant.bar_logistic import BarLogisticDeclaration, SettledForecast
from quant.bar_logistic_test import forecast
from quant.bar_walk_forward import BarWalkForwardDeclaration, LabelInterval, walk_forward_bar_drift

_BAR_MS = 300_000


def observation(index: int, rise: bool, start: int, end: int) -> LabelInterval:
    return LabelInterval(SettledForecast(forecast(index, rise), int(rise), end * _BAR_MS), start * _BAR_MS)


def test_purges_touching_labels_and_accounts_for_every_trial() -> None:
    up = observation(1, True, 13, 16)
    down = observation(3, False, 15, 18)
    touching = observation(5, False, 17, 25)
    target = observation(18, True, 25, 32)
    declaration = BarWalkForwardDeclaration(
        BarLogisticDeclaration(Decimal("0.25")), target.settled.forecast.config.cutoff_ms
    )

    (fold,) = walk_forward_bar_drift(declaration, (up, down, touching, target)).folds

    assert fold.training_cutoffs_ms == (up.settled.forecast.config.cutoff_ms, down.settled.forecast.config.cutoff_ms)
    assert fold.purged_cutoffs_ms == (touching.settled.forecast.config.cutoff_ms,)
    assert tuple(score.trial for score in fold.report.trials) == BAR_DRIFT_TRIALS
    for score, delta in zip(fold.report.trials, fold.brier_deltas, strict=True):
        assert score.probability is not None
        assert delta == (Fraction(score.probability) - 1) ** 2 - Fraction(1, 4)
    assert any(delta is not None and delta < 0 for delta in fold.brier_deltas)


def test_failed_fold_retains_trials_and_later_fold_expands() -> None:
    up = observation(1, True, 13, 16)
    down = observation(8, False, 20, 22)
    target = observation(18, True, 25, 32)
    declaration = BarWalkForwardDeclaration(
        BarLogisticDeclaration(Decimal("0.25")), down.settled.forecast.config.cutoff_ms
    )
    failed, scored = walk_forward_bar_drift(declaration, (up, down, target)).folds

    assert [score.failure for score in failed.report.trials] == ["missing_outcome_class"] * len(BAR_DRIFT_TRIALS)
    assert failed.brier_deltas == (None,) * len(BAR_DRIFT_TRIALS)
    assert scored.training_cutoffs_ms == (up.settled.forecast.config.cutoff_ms, down.settled.forecast.config.cutoff_ms)


def test_rejects_repeated_decision_cutoffs() -> None:
    row = observation(1, True, 13, 16)
    declaration = BarWalkForwardDeclaration(BarLogisticDeclaration(Decimal("0.25")), 1)
    with pytest.raises(ValueError):
        walk_forward_bar_drift(declaration, (row, row))


def test_rejects_empty_label_interval() -> None:
    row = observation(1, True, 13, 16)
    with pytest.raises(ValueError):
        replace(row, label_start_ms=row.settled.label_available_ms)


def test_rejects_missing_targets() -> None:
    row = observation(1, True, 13, 16)
    declaration = BarWalkForwardDeclaration(BarLogisticDeclaration(Decimal("0.25")), 100 * _BAR_MS)
    with pytest.raises(ValueError):
        walk_forward_bar_drift(declaration, (row,))


def test_rejects_non_integer_first_target_cutoff() -> None:
    with pytest.raises(ValueError):
        BarWalkForwardDeclaration(BarLogisticDeclaration(Decimal("0.25")), True)


def test_purges_unavailable_label_even_before_later_opening() -> None:
    unresolved = observation(5, False, 17, 31)
    target = observation(18, True, 32, 35)
    declaration = BarWalkForwardDeclaration(
        BarLogisticDeclaration(Decimal("0.25")), target.settled.forecast.config.cutoff_ms
    )

    (fold,) = walk_forward_bar_drift(declaration, (unresolved, target)).folds

    assert fold.purged_cutoffs_ms == (unresolved.cutoff_ms,)
    assert fold.training_cutoffs_ms == ()


def test_rejects_mixed_sources_even_if_prior_row_would_be_purged() -> None:
    unresolved = observation(5, False, 17, 31)
    target = observation(18, True, 32, 35)
    synthetic = target.settled.forecast
    proxy = replace(synthetic, config=replace(synthetic.config, source="candle_proxy"))
    target = replace(target, settled=replace(target.settled, forecast=proxy))
    declaration = BarWalkForwardDeclaration(BarLogisticDeclaration(Decimal("0.25")), target.cutoff_ms)

    with pytest.raises(ValueError):
        walk_forward_bar_drift(declaration, (unresolved, target))
