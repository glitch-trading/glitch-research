from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest

from quant.bar_day_null import BarDayNullDeclaration, bar_day_null, bar_refit_null
from quant.bar_drift import BAR_DRIFT_TRIALS
from quant.bar_logistic import BarLogisticDeclaration
from quant.bar_walk_forward import BarWalkForwardDeclaration, LabelInterval, walk_forward_bar_drift
from quant.bar_walk_forward_test import observation

_DAY = 288
_DRAWS = BarDayNullDeclaration(seed=7, draws=1000)


def fixture() -> tuple[BarWalkForwardDeclaration, tuple[LabelInterval, ...]]:
    warmup = (observation(1, True, 13, 16), observation(3, False, 15, 18))
    targets = tuple(
        observation(index, rise, index + 12, index + 14)
        for index, rise in ((_DAY + 18, True), (_DAY + 45, True), (2 * _DAY + 18, False), (2 * _DAY + 45, False))
    )
    model = BarWalkForwardDeclaration(BarLogisticDeclaration(Decimal("0.25")), targets[0].cutoff_ms)
    return model, (*warmup, *targets)


@pytest.mark.parametrize("invalid", ["single-day", "missing-slot", "cross-day-label", "partial-first-day"])
def test_rejects_incompatible_day_blocks(invalid: str) -> None:
    model, rows = fixture()
    if invalid == "single-day":
        rows = rows[:4]
    elif invalid == "missing-slot":
        rows = rows[:-1]
    elif invalid == "cross-day-label":
        rows = (*rows[:2], replace(rows[2], label_start_ms=1), *rows[3:])
    else:
        model = replace(model, first_target_cutoff_ms=rows[3].cutoff_ms)
    with pytest.raises(ValueError):
        bar_refit_null(_DRAWS, model, rows)


def test_refits_on_permuted_training_labels_and_counts_all_draws() -> None:
    model, rows = fixture()
    observed = walk_forward_bar_drift(model, rows)
    permuted = tuple(
        replace(row, settled=replace(row.settled, outcome=donor.settled.outcome))
        for row, donor in zip(rows[2:], (*rows[4:], *rows[2:4]), strict=True)
    )
    swapped = walk_forward_bar_drift(model, (*rows[:2], *permuted))

    report = bar_refit_null(_DRAWS, model, rows)
    fixed = bar_day_null(_DRAWS, observed)
    assert report.observed == observed
    assert report.day_orders == fixed.day_orders
    assert report.utc_day_starts_ms == fixed.utc_day_starts_ms
    assert tuple(trial.trial for trial in report.trials) == BAR_DRIFT_TRIALS
    for index, trial in enumerate(report.trials):
        deltas = []
        for fit in (observed, swapped):
            fold_deltas = [fold.brier_deltas[index] for fold in fit.folds]
            assert all(delta is not None for delta in fold_deltas)
            deltas.append(sum((delta for delta in fold_deltas if delta is not None), Fraction()) / len(fit.folds))
        expected = tuple(deltas[order[0]] for order in report.day_orders)
        assert trial.observed.mean_delta == deltas[0]
        assert tuple(draw.mean_delta for draw in trial.draws) == expected
        assert trial.tail_fraction == Fraction(1 + sum(delta <= deltas[0] for delta in expected), 1001)
    assert any(
        tuple(draw.mean_delta for draw in refit.draws) != held.null_deltas
        for refit, held in zip(report.trials, fixed.trials, strict=True)
    )


def test_retains_failed_folds_in_observed_fit_and_every_draw() -> None:
    model, rows = fixture()
    report = bar_refit_null(_DRAWS, model, rows[1:])
    for trial in report.trials:
        assert len(trial.draws) == 1000
        assert trial.tail_fraction is None
        for result in (trial.observed, *trial.draws):
            assert result.failures[0] == (rows[2].cutoff_ms, "missing_outcome_class")
            assert result.mean_delta is None
