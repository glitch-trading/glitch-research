from __future__ import annotations

from decimal import Decimal

from quant.proposer_gates import check_gate_fields, check_same_gates
from quant.proposer_trial import (
    ARMS,
    CONTROLS,
    ProposerStudyDeclaration,
    ProposerStudyReport,
    arm_result,
    compare,
    decide,
)

_REASONS = {
    "adopt": "the model arm beat both controls by at least the declared minimum lift at the declared alpha",
    "do_not_build": "no measurable benefit: the model arm did not beat both controls",
}


def _reason(declaration: ProposerStudyDeclaration, report: ProposerStudyReport) -> str:
    if report.decision != "adopt_for_ideation_only":
        return _REASONS[report.decision]
    missed = [
        cause
        for cause, failed in (
            ("not by the declared minimum lift", any(c.lift < declaration.minimum_lift for c in report.comparisons)),
            ("not significantly at the declared alpha", any(c.p_value > declaration.alpha for c in report.comparisons)),
        )
        if failed
    ]
    return "the model arm beat both controls on point estimate but " + " and ".join(missed)


def _usd(value: object) -> str:
    return "n/a" if value is None else f"${value}"


def _check_gate_runs(report: ProposerStudyReport) -> None:
    runs = report.gate_runs
    if len({r.proposal_id for r in runs}) != len(runs):
        raise ValueError("expected at most one gate run per proposal")
    for r in runs:
        check_gate_fields(r)
    check_same_gates(runs)
    for a in report.arms:
        arm_runs = [r for r in runs if r.arm == a.arm]
        passed = sum(r.verdict == "passed" for r in arm_runs)
        if (len(arm_runs), passed) != (a.accepted, a.validated):
            raise ValueError(
                f"the {a.arm} arm records accepted={a.accepted}, validated={a.validated} "
                f"but has {len(arm_runs)} gate run(s) with {passed} passed"
            )
    if len(runs) != sum(a.accepted for a in report.arms):
        raise ValueError("a gate run names an arm outside the study")


def _gates(report: ProposerStudyReport) -> list[str]:
    if not report.gate_runs:
        return ["- no proposal was accepted, so none entered the gates"]
    r = report.gate_runs[0]
    return [f"- gates sha256: `{r.gates_sha256}`", f"- window (ms): {r.window_start_ms} to {r.window_end_ms}"]


def render_proposer_report(declaration: ProposerStudyDeclaration, report: ProposerStudyReport) -> str:
    if report.declaration_sha256 != declaration.sha256:
        raise ValueError("the report was scored under a different study declaration")
    if tuple(a.arm for a in report.arms) != ARMS or tuple(c.control for c in report.comparisons) != CONTROLS:
        raise ValueError("expected one result per arm and one comparison per control, in the declared order")
    for a in report.arms:
        if a.trials != declaration.trials_per_arm or a != arm_result(
            a.arm, a.trials, a.accepted, a.validated, a.tokens, a.cost_usd
        ):
            raise ValueError(f"the {a.arm} arm's derived fields do not follow from its counts")
        if not 0 <= a.validated <= a.accepted <= a.trials:
            raise ValueError(
                f"the {a.arm} arm records accepted={a.accepted}, validated={a.validated} of {a.trials} trials; "
                "expected 0 <= validated <= accepted <= trials"
            )
        if type(a.tokens) is not int or a.tokens < 0:
            raise ValueError(f"the {a.arm} arm records {a.tokens} tokens; expected a nonnegative integer")
        if a.cost_usd < 0:
            raise ValueError(f"the {a.arm} arm records cost {_usd(a.cost_usd)}; expected a nonnegative cost")
        if a.arm in CONTROLS and (a.tokens or a.cost_usd):
            raise ValueError(f"the {a.arm} arm is a control but records model usage")
    spend = sum((a.cost_usd for a in report.arms), Decimal(0))
    if spend > declaration.cost_budget_usd:
        raise ValueError(f"spend {_usd(spend)} exceeds the declared budget {_usd(declaration.cost_budget_usd)}")
    if report.comparisons != compare(report.arms):
        raise ValueError("the recorded comparisons do not follow from the arm results")
    if report.decision != decide(declaration, report.comparisons):
        raise ValueError("the recorded decision does not follow from the comparisons")
    _check_gate_runs(report)
    lines = [
        "# Proposer study: decision record",
        "",
        f"Decision: **{report.decision}**. Reason: {_reason(declaration, report)}.",
        "",
        "## Frozen declaration",
        "",
        f"- sha256: `{declaration.sha256}`",
        f"- declared at (ms): {declaration.declared_at_ms}",
        f"- trials per arm: {declaration.trials_per_arm}",
        f"- models: {', '.join(declaration.models)}",
        f"- cost budget: {_usd(declaration.cost_budget_usd)}",
        f"- random seed: {declaration.random_seed}",
        f"- alpha: {declaration.alpha}; minimum lift: {declaration.minimum_lift}",
        "",
        "## Gates every arm ran through",
        "",
        *_gates(report),
        "",
        "## Gate outcomes per counted trial",
        "",
        "| arm | trials | accepted | validated | validated per trial | tokens | cost | cost per validated |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(
            f"| {a.arm} | {a.trials} | {a.accepted} | {a.validated} | {a.validated_per_trial} | {a.tokens} "
            f"| {_usd(a.cost_usd)} | {_usd(a.cost_per_validated_usd)} |"
            for a in report.arms
        ),
        "",
        "## Model arm against each control",
        "",
        "| control | lift | one-sided Fisher p |",
        "| --- | ---: | ---: |",
        *(f"| {c.control} | {c.lift} | {c.p_value:.4g} |" for c in report.comparisons),
        "",
        "## Limits",
        "",
        "- Success is counted only from gate verdicts; the model's own confidence is not an input.",
        "- Rejected drafts count as trials, so rejections lower the rate and still cost.",
        "- Offline research only. This record makes no claim of profitability and changes no live eligibility.",
        "",
    ]
    return "\n".join(lines)
