from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest

from quant.proposer_gates import GateRun
from quant.proposer_trial import (
    Arm,
    Proposal,
    ProposerStudyDeclaration,
    ProposerStudyReport,
    Review,
    Verdict,
    check_prompt,
    evaluate_proposer_study,
    random_control,
)

DECLARATION = ProposerStudyDeclaration(
    declared_at_ms=1_000,
    trials_per_arm=10,
    models=("model-a",),
    cost_budget_usd=Decimal("5"),
    random_seed=7,
    alpha=Fraction(1, 20),
    minimum_lift=Fraction(1, 10),
)


def _proposal(arm: Arm, index: int, review: Review = "accepted", verdict: Verdict | None = "failed") -> Proposal:
    is_model = arm == "model"
    return Proposal(
        proposal_id=f"{arm}-{index}",
        arm=arm,
        drafted_at_ms=2_000,
        hypothesis="drift persists after a funding print",
        mechanism="slow hedging demand",
        falsifier="no drift in the next six hours",
        review=review,
        verdict=verdict,
        model="model-a" if is_model else None,
        tokens=1_000 if is_model else 0,
        cost_usd=Decimal("0.25") if is_model else Decimal(0),
    )


def _arm(arm: Arm, passed: int, rejected: int = 0) -> list[Proposal]:
    rows = [_proposal(arm, i, verdict="passed") for i in range(passed)]
    rows += [_proposal(arm, passed + i, review="rejected", verdict=None) for i in range(rejected)]
    rows += [_proposal(arm, i) for i in range(len(rows), DECLARATION.trials_per_arm)]
    return rows


def _study(model: int, human: int, rand: int, model_rejected: int = 0) -> tuple[Proposal, ...]:
    return (*_arm("model", model, model_rejected), *_arm("human", human), *_arm("random", rand))


GATES = "ab" * 32


def _gate_runs(proposals: tuple[Proposal, ...]) -> tuple[GateRun, ...]:
    return tuple(
        GateRun(p.proposal_id, p.arm, GATES, 10_000, 20_000, p.verdict)
        for p in proposals
        if p.review == "accepted" and p.verdict is not None
    )


def _evaluate(
    proposals: tuple[Proposal, ...], declaration: ProposerStudyDeclaration = DECLARATION
) -> ProposerStudyReport:
    return evaluate_proposer_study(declaration, proposals, _gate_runs(proposals))


def test_rejected_proposals_count_as_trials_and_cost() -> None:
    report = _evaluate(_study(2, 1, 0, model_rejected=4))
    model = report.arms[0]
    assert (model.trials, model.accepted, model.validated) == (10, 6, 2)
    assert model.validated_per_trial == Fraction(1, 5)
    assert (model.tokens, model.cost_usd, model.cost_per_validated_usd) == (10_000, Decimal("2.50"), Decimal("1.25"))
    assert report.declaration_sha256 == DECLARATION.sha256


def test_no_benefit_is_recorded_as_do_not_build() -> None:
    report = _evaluate(_study(0, 1, 0))
    assert report.decision == "do_not_build"
    assert report.arms[0].cost_per_validated_usd is None
    assert [c.p_value for c in report.comparisons] == [1.0, 1.0]


def test_point_lift_without_significance_is_ideation_only() -> None:
    report = _evaluate(_study(2, 1, 1))
    assert [c.lift for c in report.comparisons] == [Fraction(1, 10)] * 2
    assert all(c.p_value > DECLARATION.alpha for c in report.comparisons)
    assert report.decision == "adopt_for_ideation_only"


def test_significant_lift_over_both_controls_adopts() -> None:
    report = _evaluate(_study(8, 1, 0))
    assert all(c.p_value <= DECLARATION.alpha for c in report.comparisons)
    assert report.decision == "adopt"


def test_a_tie_with_the_controls_is_no_benefit() -> None:
    report = _evaluate(_study(1, 1, 1))
    assert [c.lift for c in report.comparisons] == [0, 0]
    assert report.decision == "do_not_build"


def test_contaminated_and_blocked_verdicts_are_not_validated() -> None:
    rows = list(_study(0, 0, 0))
    rows[0] = replace(rows[0], verdict="contaminated")
    rows[1] = replace(rows[1], verdict="blocked")
    assert _evaluate(tuple(rows)).arms[0].validated == 0


@pytest.mark.parametrize(
    ("index", "change", "message"),
    (
        (0, {"arm": "bot"}, "unknown arm"),
        (0, {"verdict": "PASSED"}, "unknown review or verdict"),
        (0, {"review": "Accepted", "verdict": None}, "unknown review or verdict"),
        (0, {"drafted_at_ms": 999}, "before the study was declared"),
        (0, {"review": "rejected"}, "only accepted proposals"),
        (0, {"verdict": None}, "only accepted proposals"),
        (0, {"model": "model-b"}, "undeclared model"),
        (0, {"falsifier": " "}, "falsifier"),
        (0, {"cost_usd": Decimal("-1")}, "cost accounting"),
        (0, {"cost_usd": 0.25}, "cost accounting"),
        (0, {"tokens": -1}, "cost accounting"),
        (0, {"cost_usd": Decimal("3")}, "exceeded the declared budget"),
        (10, {"tokens": 5}, "records model usage"),
        (10, {"arm": "model", "model": "model-a"}, "exactly 10 trials"),
        (1, {"proposal_id": "model-0"}, "unique proposal"),
    ),
)
def test_invalid_ledgers_are_rejected(index: int, change: dict[str, object], message: str) -> None:
    rows = list(_study(1, 1, 1))
    rows[index] = replace(rows[index], **change)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=message):
        _evaluate(tuple(rows))


def test_scoring_requires_a_gate_run_for_every_accepted_proposal() -> None:
    study = _study(8, 1, 0)
    with pytest.raises(ValueError, match="10 accepted proposal.*no gate run: model-0"):
        evaluate_proposer_study(DECLARATION, study, _gate_runs(study)[10:])


def test_missing_trial_is_rejected() -> None:
    with pytest.raises(ValueError, match="exactly 10 trials"):
        _evaluate(_study(1, 1, 1)[1:])


@pytest.mark.parametrize(
    "change",
    (
        {"declared_at_ms": -1},
        {"trials_per_arm": 0},
        {"models": ()},
        {"models": ("a", "a")},
        {"models": (" ",)},
        {"cost_budget_usd": Decimal("NaN")},
        {"cost_budget_usd": Decimal(0)},
        {"random_seed": 7.0},
        {"alpha": 0.05},
        {"minimum_lift": Fraction(1)},
    ),
)
def test_invalid_declarations_are_rejected(change: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        replace(DECLARATION, **change)  # type: ignore[arg-type]


def test_declaration_hash_changes_with_the_sample_size() -> None:
    assert replace(DECLARATION, trials_per_arm=11).sha256 != DECLARATION.sha256


def test_prompt_quoting_a_withheld_result_is_rejected() -> None:
    withheld = ("breakout-168-48 verdict: FAILED", "holdout sharpe 0.31")
    with pytest.raises(ValueError, match="1 withheld"):
        check_prompt("Propose a study. Note: Holdout Sharpe 0.31 last time.", withheld)
    assert len(check_prompt("Propose a study on funding carry.", withheld)) == 64
    with pytest.raises(ValueError, match="nonempty withheld"):
        check_prompt("Propose a study.", ())
    with pytest.raises(ValueError, match="nonempty withheld"):
        check_prompt("Propose a study.", (" ",))


def test_random_control_is_reproducible_from_the_declared_seed() -> None:
    grid = tuple(f"spec-{i}" for i in range(40))
    draw = random_control(DECLARATION, grid)
    assert draw == random_control(DECLARATION, grid)
    assert len(set(draw)) == DECLARATION.trials_per_arm
    assert draw != random_control(replace(DECLARATION, random_seed=8), grid)
    with pytest.raises(ValueError, match="unique specs"):
        random_control(DECLARATION, grid[:9])
    with pytest.raises(ValueError, match="unique specs"):
        random_control(DECLARATION, (*grid, grid[0]))
