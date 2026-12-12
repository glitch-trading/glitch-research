from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import pytest

from quant.polymarket_joint_sizing import Binary, JointConfig, compare
from quant.polymarket_tail_stress import TailObservation, TailWindow, fit_tail_stress

D = Decimal
LAW = (D("0.1"), D("0.2"), D("0.3"), D("0.4"))
WINDOW = TailWindow(10, 20, 2, 1, "synthetic")
HISTORY = (
    TailObservation(10, 11, (False, False)),
    TailObservation(12, 13, (False, True)),
    TailObservation(14, 15, (True, False)),
    TailObservation(16, 17, (True, True)),
)


def test_rejects_duplicate_eligible_slots() -> None:
    with pytest.raises(ValueError):
        fit_tail_stress(WINDOW, (*HISTORY, HISTORY[0]), LAW)


def test_rejects_insufficient_adverse_evidence() -> None:
    with pytest.raises(ValueError):
        fit_tail_stress(replace(WINDOW, minimum_conditioning_hits=3), HISTORY, LAW)


def test_freeze_excludes_out_of_window_and_unavailable_outcomes() -> None:
    late = (
        TailObservation(9, 10, (False, False)),
        TailObservation(18, 20, (False, False)),
        TailObservation(19, 21, (False, False)),
        TailObservation(20, 21, (False, False)),
    )
    assert fit_tail_stress(WINDOW, (*late, *HISTORY), LAW) == fit_tail_stress(WINDOW, HISTORY, LAW)


def test_shrunk_stress_accounts_for_all_in_loss() -> None:
    fit = fit_tail_stress(WINDOW, HISTORY, LAW)
    assert (fit.all_adverse_hits, fit.conditioning_hits, fit.comonotonic_probability) == (1, 2, D("0.3"))
    assert fit.stressed_probability == D("0.2")

    config = JointConfig(D("100"), D("30"))
    binaries = (Binary(D("0.4"), D("0.1"), D("20")),) * 2
    for probability in (fit.stressed_probability, fit.comonotonic_probability):
        result = compare(config, binaries, LAW, probability)
        assert result.equal_clips.all_adverse_loss == config.budget
        assert result.equal_clips.stressed_expected_loss == config.budget * probability
        assert all(
            allocation.all_adverse_loss <= config.budget
            for allocation in (result.joint, result.independent, result.equal_clips)
        )


def test_stress_keeps_baseline_floor() -> None:
    law = (D("0.25"), D("0.05"), D("0.15"), D("0.55"))
    assert fit_tail_stress(WINDOW, HISTORY, law).stressed_probability == D("0.25")


def test_stress_rounds_up_at_the_solver_boundary() -> None:
    law = (D("0.1"), D("0.25"), D("0.3"), D("0.35"))
    assert fit_tail_stress(WINDOW, HISTORY, law).stressed_probability == D("0.233333333333333334")


@pytest.mark.parametrize(
    "kwargs",
    (
        {"freeze_at": 10},
        {"comonotonic_pseudocount": -1},
        {"source": "unknown"},
        {"unknown": True},
    ),
)
def test_rejects_invalid_window_declaration(kwargs: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        replace(WINDOW, **kwargs)  # type: ignore[arg-type]


def test_rejects_availability_before_slot() -> None:
    with pytest.raises(ValueError):
        TailObservation(10, 9, (True,))


def test_rejects_wrong_outcome_width() -> None:
    with pytest.raises(ValueError):
        fit_tail_stress(WINDOW, (TailObservation(10, 11, (True,)),), LAW)


def test_rejects_incomplete_law() -> None:
    with pytest.raises(ValueError):
        fit_tail_stress(WINDOW, HISTORY, LAW[:-1])
