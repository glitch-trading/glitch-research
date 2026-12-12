from __future__ import annotations

from dataclasses import replace
from decimal import Decimal as D, localcontext

import pytest

from quant.kelly_simulation import run, synthetic_declaration
from quant.polymarket_sizing import DrawdownKelly


def test_synthetic_study_records_frozen_grid_and_is_deterministic() -> None:
    declaration = replace(synthetic_declaration(), paths=20, days_per_path=8)
    report = run(declaration)
    with localcontext(prec=3):
        assert report == run(declaration)
    assert [(trial.policy, trial.true_probability) for trial in report.trials] == [
        (policy, probability) for policy in declaration.policies for probability in declaration.true_probabilities
    ]
    assert report.float_fields == ()
    assert all(trial.result is not None for trial in report.trials)


def test_declared_grid_rejects_duplicate_policy() -> None:
    declaration = synthetic_declaration()
    policy = DrawdownKelly(D(".8"), D(".1"))
    with pytest.raises(ValueError):
        replace(declaration, policies=(policy, policy))


def test_synthetic_accounting_for_certain_binary_outcomes() -> None:
    declaration = replace(
        synthetic_declaration(),
        policies=(DrawdownKelly(D(".8"), D(".1")),),
        true_probabilities=(D(0), D(1)),
        paths=2,
        pool_days=1,
        days_per_path=1,
        resolutions_per_day=1,
    )
    loss, win = run(declaration).trials
    assert loss.result is not None and win.result is not None
    fraction = loss.result.tranche.fraction
    with localcontext(prec=50):
        assert loss.result.mean_final_wealth == 1 - fraction
        assert win.result.mean_final_wealth == 1 + fraction
    assert loss.result.mean_peak_drawdown == fraction
    assert win.result.mean_peak_drawdown == 0


def test_trial_ledger_keeps_arithmetic_failure() -> None:
    base = synthetic_declaration()
    declaration = replace(
        base,
        policies=base.policies[:1],
        true_probabilities=(D(1),),
        inputs=replace(base.inputs, bankroll=D("9e1000002")),
        paths=1,
        pool_days=1,
        days_per_path=1,
        resolutions_per_day=1,
    )
    (trial,) = run(declaration).trials
    assert (trial.policy, trial.true_probability, trial.result, trial.failure) == (
        declaration.policies[0],
        D(1),
        None,
        "decimal_arithmetic",
    )
