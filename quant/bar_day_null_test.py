from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from itertools import permutations

import pytest

from quant.bar_day_null import BarDayNullDeclaration, bar_day_null
from quant.bar_drift import BAR_DRIFT_TRIALS
from quant.bar_logistic import BarLogisticDeclaration
from quant.bar_walk_forward import BarWalkForwardDeclaration, BarWalkForwardReport, walk_forward_bar_drift
from quant.bar_walk_forward_test import observation

_DAY_BARS = 288
_CONFIG = BarDayNullDeclaration(seed=7, draws=1000)


def observed(days: int = 2) -> BarWalkForwardReport:
    up = observation(1, True, 13, 16)
    down = observation(3, False, 15, 18)
    targets = tuple(
        observation(day * _DAY_BARS + slot, rise, day * _DAY_BARS + slot + 12, day * _DAY_BARS + slot + 14)
        for day, directions in enumerate(((True, False), (False, True), (True, True))[:days], start=1)
        for slot, rise in zip((18, 30), directions, strict=True)
    )
    baselines = ("0.4", "0.6", "0.55", "0.45", "0.3", "0.65")[: len(targets)]
    targets = tuple(
        replace(row, settled=replace(row.settled, forecast=replace(row.settled.forecast, baseline=baseline)))
        for row, baseline in zip(targets, map(Decimal, baselines), strict=True)
    )
    declaration = BarWalkForwardDeclaration(BarLogisticDeclaration(Decimal("0.25")), targets[0].cutoff_ms)
    return walk_forward_bar_drift(declaration, (up, down, *targets))


@pytest.mark.parametrize(("seed", "draws"), [(True, 1000), (7, 999)])
def test_rejects_invalid_permutation_declaration(seed: int, draws: int) -> None:
    with pytest.raises(ValueError):
        BarDayNullDeclaration(seed=seed, draws=draws)


def test_rejects_single_utc_day() -> None:
    report = observed()
    with pytest.raises(ValueError):
        bar_day_null(_CONFIG, replace(report, folds=report.folds[:2]))


def test_rejects_mismatched_intraday_slots() -> None:
    report = observed()
    with pytest.raises(ValueError):
        bar_day_null(_CONFIG, replace(report, folds=report.folds[:-1]))


def test_rejects_cross_day_label_interval() -> None:
    report = observed()
    first, *rest = report.folds
    with pytest.raises(ValueError):
        bar_day_null(_CONFIG, replace(report, folds=(replace(first, label_start_ms=1), *rest)))


@pytest.mark.parametrize("days", [2, 3])
def test_block_draws_keep_intraday_order_and_account_for_every_trial(days: int) -> None:
    report = observed(days)
    result = bar_day_null(_CONFIG, report)
    assert result == bar_day_null(_CONFIG, report)
    assert tuple(trial.trial for trial in result.trials) == BAR_DRIFT_TRIALS
    assert len(result.day_orders) == _CONFIG.draws
    observed_order = tuple(range(days))
    assert set(result.day_orders) == set(permutations(observed_order))

    for index, trial in enumerate(result.trials):
        expected = {}
        for order in set(result.day_orders):
            labels = [fold.outcome for day in order for fold in report.folds[day * 2 : day * 2 + 2]]
            deltas = []
            for fold, outcome in zip(report.folds, labels, strict=True):
                probability = fold.report.trials[index].probability
                assert probability is not None
                deltas.append((Fraction(probability) - outcome) ** 2 - (Fraction(fold.report.baseline) - outcome) ** 2)
            expected[order] = sum(deltas, Fraction()) / len(labels)
        assert trial.observed_delta == expected[observed_order]
        assert trial.null_deltas == tuple(expected[order] for order in result.day_orders)
        assert trial.tail_fraction == Fraction(
            1 + sum(expected[order] <= expected[observed_order] for order in result.day_orders), 1 + _CONFIG.draws
        )
        scores = {observed_order: trial.observed_delta}
        for order, delta in zip(result.day_orders, trial.null_deltas, strict=True):
            assert scores.setdefault(order, delta) is delta


def test_failed_forecast_keeps_trial_without_a_tail_fraction() -> None:
    report = observed()
    first, *rest = report.folds
    score, *other_scores = first.report.trials
    failed = replace(score, probability=None, coefficient=None, failure="numeric_failure")
    first = replace(first, report=replace(first.report, trials=(failed, *other_scores)))
    result = bar_day_null(_CONFIG, replace(report, folds=(first, *rest)))

    trial, *others = result.trials
    assert trial.failures == ((first.report.target.cutoff_ms, "numeric_failure"),)
    assert trial.observed_delta is None
    assert trial.null_deltas == ()
    assert trial.tail_fraction is None
    assert all(other.tail_fraction is not None for other in others)
