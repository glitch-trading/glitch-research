from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction

import pytest

from quant.proposer_report import render_proposer_report
from quant.proposer_trial import ControlComparison, evaluate_proposer_study
from quant.proposer_trial_test import DECLARATION, _study


def test_no_benefit_is_written_down_with_its_reason() -> None:
    text = render_proposer_report(DECLARATION, evaluate_proposer_study(DECLARATION, _study(0, 1, 0)))
    assert "Decision: **do_not_build**. Reason: no measurable benefit" in text
    assert f"- sha256: `{DECLARATION.sha256}`" in text
    assert "| model | 10 | 10 | 0 | 0 | 10000 | $2.50 | n/a |" in text
    assert "| human | 10 | 10 | 1 | 1/10 | 0 | $0 | $0 |" in text
    assert "| human | -1/10 | 1 |" in text
    assert "no claim of profitability" in text


def test_adoption_records_cost_per_validated_result() -> None:
    text = render_proposer_report(DECLARATION, evaluate_proposer_study(DECLARATION, _study(8, 1, 0)))
    assert "Decision: **adopt**." in text
    assert "| model | 10 | 10 | 8 | 4/5 | 10000 | $2.50 | $0.3125 |" in text
    assert "| random | 4/5 | 0.0003572 |" in text


def test_a_report_from_another_declaration_is_rejected() -> None:
    report = evaluate_proposer_study(DECLARATION, _study(0, 1, 0))
    with pytest.raises(ValueError, match="different study declaration"):
        render_proposer_report(replace(DECLARATION, trials_per_arm=11), report)


def test_an_edited_decision_is_rejected() -> None:
    report = evaluate_proposer_study(DECLARATION, _study(0, 1, 0))
    with pytest.raises(ValueError, match="does not follow"):
        render_proposer_report(DECLARATION, replace(report, decision="adopt"))


def test_a_dropped_comparison_is_rejected() -> None:
    report = evaluate_proposer_study(DECLARATION, _study(8, 1, 0))
    with pytest.raises(ValueError, match="one comparison per control"):
        render_proposer_report(DECLARATION, replace(report, comparisons=report.comparisons[:1]))


@pytest.mark.parametrize(
    ("minimum_lift", "model", "human", "reason"),
    [
        (Fraction(1, 10), 2, 0, "but not significantly at the declared alpha."),
        (Fraction(9, 10), 8, 1, "but not by the declared minimum lift."),
        (Fraction(1, 5), 2, 1, "but not by the declared minimum lift and not significantly at the declared alpha."),
    ],
)
def test_ideation_only_names_the_test_that_failed(minimum_lift: Fraction, model: int, human: int, reason: str) -> None:
    declaration = replace(DECLARATION, minimum_lift=minimum_lift)
    report = evaluate_proposer_study(declaration, _study(model, human, 0))
    assert report.decision == "adopt_for_ideation_only"
    assert (
        f"Decision: **adopt_for_ideation_only**. Reason: the model arm beat both controls on point estimate {reason}"
        in render_proposer_report(declaration, report)
    )


@pytest.mark.parametrize(
    "edit", [lambda c: replace(c, lift=Fraction(9, 10)), lambda c: replace(c, p_value=0.01)], ids=["lift", "p"]
)
def test_an_edited_comparison_is_rejected(edit: Callable[[ControlComparison], ControlComparison]) -> None:
    report = evaluate_proposer_study(DECLARATION, _study(8, 1, 0))
    comparisons = (edit(report.comparisons[0]), report.comparisons[1])
    assert report.decision == "adopt"
    with pytest.raises(ValueError, match="comparisons do not follow"):
        render_proposer_report(DECLARATION, replace(report, comparisons=comparisons))
