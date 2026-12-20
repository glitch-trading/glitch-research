from __future__ import annotations

from quant.proposer_trial import ARMS, CONTROLS, ProposerStudyDeclaration, ProposerStudyReport, decide

_REASONS = {
    "adopt": "the model arm beat both controls by at least the declared minimum lift at the declared alpha",
    "adopt_for_ideation_only": "the model arm beat both controls on point estimate but not by the declared margin",
    "do_not_build": "no measurable benefit: the model arm did not beat both controls",
}


def _usd(value: object) -> str:
    return "n/a" if value is None else f"${value}"


def render_proposer_report(declaration: ProposerStudyDeclaration, report: ProposerStudyReport) -> str:
    if report.declaration_sha256 != declaration.sha256:
        raise ValueError("the report was scored under a different study declaration")
    if tuple(a.arm for a in report.arms) != ARMS or tuple(c.control for c in report.comparisons) != CONTROLS:
        raise ValueError("expected one result per arm and one comparison per control, in the declared order")
    if report.decision != decide(declaration, report.comparisons):
        raise ValueError("the recorded decision does not follow from the comparisons")
    lines = [
        "# Proposer study: decision record",
        "",
        f"Decision: **{report.decision}**. Reason: {_REASONS[report.decision]}.",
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
