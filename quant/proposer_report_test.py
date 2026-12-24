from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest

from quant.proposer_gates import GateRun
from quant.proposer_report import render_proposer_report
from quant.proposer_trial import (
    ArmResult,
    ControlComparison,
    ProposerStudyReport,
    arm_result,
    compare,
    decide,
)
from quant.proposer_trial_test import DECLARATION, GATES, _evaluate, _study


def test_no_benefit_is_written_down_with_its_reason() -> None:
    text = render_proposer_report(DECLARATION, _evaluate(_study(0, 1, 0)))
    assert "Decision: **do_not_build**. Reason: no measurable benefit" in text
    assert f"- sha256: `{DECLARATION.sha256}`" in text
    assert "| model | 10 | 10 | 0 | 0 | 10000 | $2.50 | n/a |" in text
    assert "| human | 10 | 10 | 1 | 1/10 | 0 | $0 | $0 |" in text
    assert "| human | -1/10 | 1 |" in text
    assert "no claim of profitability" in text


def test_adoption_records_cost_per_validated_result() -> None:
    text = render_proposer_report(DECLARATION, _evaluate(_study(8, 1, 0)))
    assert "Decision: **adopt**." in text
    assert "| model | 10 | 10 | 8 | 4/5 | 10000 | $2.50 | $0.3125 |" in text
    assert "| random | 4/5 | 0.0003572 |" in text


def test_a_report_from_another_declaration_is_rejected() -> None:
    report = _evaluate(_study(0, 1, 0))
    with pytest.raises(ValueError, match="different study declaration"):
        render_proposer_report(replace(DECLARATION, trials_per_arm=11), report)


def test_an_edited_decision_is_rejected() -> None:
    report = _evaluate(_study(0, 1, 0))
    with pytest.raises(ValueError, match="does not follow"):
        render_proposer_report(DECLARATION, replace(report, decision="adopt"))


def test_a_dropped_comparison_is_rejected() -> None:
    report = _evaluate(_study(8, 1, 0))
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
    report = _evaluate(_study(model, human, 0), declaration)
    assert report.decision == "adopt_for_ideation_only"
    assert (
        f"Decision: **adopt_for_ideation_only**. Reason: the model arm beat both controls on point estimate {reason}"
        in render_proposer_report(declaration, report)
    )


@pytest.mark.parametrize(
    "edit", [lambda c: replace(c, lift=Fraction(9, 10)), lambda c: replace(c, p_value=0.01)], ids=["lift", "p"]
)
def test_an_edited_comparison_is_rejected(edit: Callable[[ControlComparison], ControlComparison]) -> None:
    report = _evaluate(_study(8, 1, 0))
    comparisons = (edit(report.comparisons[0]), report.comparisons[1])
    assert report.decision == "adopt"
    with pytest.raises(ValueError, match="comparisons do not follow"):
        render_proposer_report(DECLARATION, replace(report, comparisons=comparisons))


@pytest.mark.parametrize(
    "edit",
    [
        lambda a: replace(a, validated_per_trial=Fraction(9, 10)),
        lambda a: replace(a, cost_per_validated_usd=Decimal("0.01")),
        lambda a: replace(a, trials=9, validated_per_trial=Fraction(a.validated, 9)),
    ],
    ids=["rate", "cost-per-validated", "trials"],
)
def test_an_arm_whose_derived_fields_do_not_follow_from_its_counts_is_rejected(
    edit: Callable[[ArmResult], ArmResult],
) -> None:
    report = _evaluate(_study(1, 1, 0))
    arms = (edit(report.arms[0]), *report.arms[1:])
    forged = replace(report, arms=arms, comparisons=compare(arms))
    forged = replace(forged, decision=decide(DECLARATION, forged.comparisons))
    with pytest.raises(ValueError, match="do not follow from its counts"):
        render_proposer_report(DECLARATION, forged)


def _forge(report: ProposerStudyReport, *leading: ArmResult) -> ProposerStudyReport:
    arms = (*leading, *report.arms[len(leading) :])
    comparisons = compare(arms)
    return replace(report, arms=arms, comparisons=comparisons, decision=decide(DECLARATION, comparisons))


@pytest.mark.parametrize(
    ("accepted", "validated"),
    [(3, 4), (11, 2), (-1, 0)],
    ids=["over-accepted", "over-trials", "negative"],
)
def test_an_arm_with_inconsistent_counts_is_rejected(accepted: int, validated: int) -> None:
    report = _evaluate(_study(1, 1, 0))
    model = report.arms[0]
    forged = _forge(report, arm_result("model", model.trials, accepted, validated, model.tokens, model.cost_usd))
    with pytest.raises(ValueError, match=rf"accepted={accepted}, validated={validated}"):
        render_proposer_report(DECLARATION, forged)


def test_the_reproduced_inconsistent_adopt_is_rejected() -> None:
    report = _evaluate(_study(1, 1, 0))
    model = report.arms[0]
    forged = _forge(report, arm_result("model", model.trials, 0, 9, model.tokens, model.cost_usd))
    assert forged.decision == "adopt"
    with pytest.raises(ValueError, match="accepted=0, validated=9"):
        render_proposer_report(DECLARATION, forged)


def test_spend_over_the_declared_budget_is_rejected() -> None:
    report = _evaluate(_study(8, 1, 0))
    model = report.arms[0]
    over = DECLARATION.cost_budget_usd + Decimal("0.01")
    forged = _forge(report, arm_result("model", model.trials, model.accepted, model.validated, model.tokens, over))
    with pytest.raises(ValueError, match=r"spend \$5.01 exceeds the declared budget \$5"):
        render_proposer_report(DECLARATION, forged)


def test_spend_at_the_declared_budget_still_renders() -> None:
    report = _evaluate(_study(8, 1, 0))
    model = report.arms[0]
    at = DECLARATION.cost_budget_usd
    text = render_proposer_report(
        DECLARATION,
        _forge(report, arm_result("model", model.trials, model.accepted, model.validated, model.tokens, at)),
    )
    assert "Decision: **adopt**." in text
    assert "| model | 10 | 10 | 8 | 4/5 | 10000 | $5 | $0.625 |" in text


def test_a_negative_arm_cost_is_rejected() -> None:
    report = _evaluate(_study(8, 1, 0))
    model, human = report.arms[:2]
    forged = _forge(
        report,
        arm_result("model", model.trials, model.accepted, model.validated, model.tokens, Decimal(6)),
        arm_result("human", human.trials, human.accepted, human.validated, human.tokens, Decimal(-1)),
    )
    assert forged.decision == "adopt"
    with pytest.raises(ValueError, match=r"the human arm records cost \$-1"):
        render_proposer_report(DECLARATION, forged)


@pytest.mark.parametrize(("tokens", "cost"), [(0, Decimal("0.01")), (1, Decimal(0))], ids=["cost", "tokens"])
def test_a_control_arm_with_model_usage_is_rejected(tokens: int, cost: Decimal) -> None:
    report = _evaluate(_study(8, 1, 0))
    model, human = report.arms[:2]
    forged = _forge(report, model, arm_result("human", human.trials, human.accepted, human.validated, tokens, cost))
    with pytest.raises(ValueError, match="the human arm is a control but records model usage"):
        render_proposer_report(DECLARATION, forged)


def test_a_negative_model_token_count_is_rejected() -> None:
    report = _evaluate(_study(8, 1, 0))
    model = report.arms[0]
    forged = _forge(report, arm_result("model", model.trials, model.accepted, model.validated, -5, model.cost_usd))
    assert forged.decision == "adopt"
    with pytest.raises(ValueError, match="the model arm records -5 tokens; expected a nonnegative integer"):
        render_proposer_report(DECLARATION, forged)


def test_the_record_names_the_gates_every_arm_ran_through() -> None:
    text = render_proposer_report(DECLARATION, _evaluate(_study(8, 1, 0)))
    assert f"- gates sha256: `{GATES}`\n- window (ms): 10000 to 20000" in text


def test_a_study_with_nothing_accepted_renders_without_gates() -> None:
    study = tuple(replace(p, review="rejected", verdict=None) for p in _study(0, 0, 0))
    text = render_proposer_report(DECLARATION, _evaluate(study))
    assert "- no proposal was accepted, so none entered the gates" in text


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda runs: (), "model arm records accepted=10, validated=8 but has 0 gate run"),
        (lambda runs: runs[1:], "model arm records accepted=10, validated=8 but has 9 gate run"),
        (lambda runs: (replace(runs[0], verdict="failed"), *runs[1:]), "validated=8 but has 10 gate run.*7 passed"),
        (lambda runs: (replace(runs[0], arm="human"), *runs[1:]), "model arm records accepted=10"),
        (lambda runs: (*runs[:-1], replace(runs[-1], gates_sha256="cd" * 32)), "same gates and window"),
        (lambda runs: (*runs[:-1], replace(runs[-1], window_end_ms=21_000)), "same gates and window"),
        (lambda runs: (*runs[:-1], replace(runs[-1], window_end_ms=10_000)), "empty or malformed window"),
        (lambda runs: (*runs[:-1], replace(runs[-1], gates_sha256="")), "malformed gates hash"),
        (lambda runs: (*runs, runs[-1]), "at most one gate run"),
        (lambda runs: (*runs, replace(runs[-1], proposal_id="bot-0", arm="bot")), "arm outside the study"),
    ],
    ids=["none", "dropped", "verdict", "arm", "gates", "window", "empty-window", "hash", "repeat", "unknown-arm"],
)
def test_a_report_whose_gate_runs_do_not_support_it_is_rejected(
    edit: Callable[[tuple[GateRun, ...]], tuple[GateRun, ...]], message: str
) -> None:
    report = _evaluate(_study(8, 1, 0))
    with pytest.raises(ValueError, match=message):
        render_proposer_report(DECLARATION, replace(report, gate_runs=edit(report.gate_runs)))
