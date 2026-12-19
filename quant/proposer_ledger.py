from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from quant._json import publish
from quant.proposer_trial import (
    Arm,
    Proposal,
    ProposerStudyDeclaration,
    ProposerStudyReport,
    Review,
    Verdict,
    check_proposal,
    evaluate_proposer_study,
)

SCHEMA = "proposer-study-v1"
_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Draft:
    proposal_id: str
    arm: Arm
    drafted_at_ms: int
    hypothesis: str
    mechanism: str
    falsifier: str
    model: str | None
    tokens: int
    cost_usd: Decimal
    prompt_sha256: str | None


def declare_proposer_study(run: Path, declaration: ProposerStudyDeclaration) -> None:
    run.mkdir(mode=0o700)
    (run / "trials").mkdir(mode=0o700)
    publish(
        run / "declaration.json", {"schema": SCHEMA, "sha256": declaration.sha256, "declaration": asdict(declaration)}
    )


def _declaration(run: Path) -> ProposerStudyDeclaration:
    raw = json.loads((run / "declaration.json").read_text())
    fields = raw["declaration"]
    declaration = ProposerStudyDeclaration(
        declared_at_ms=fields["declared_at_ms"],
        trials_per_arm=fields["trials_per_arm"],
        models=tuple(fields["models"]),
        cost_budget_usd=Decimal(fields["cost_budget_usd"]),
        random_seed=fields["random_seed"],
        alpha=Fraction(fields["alpha"]),
        minimum_lift=Fraction(fields["minimum_lift"]),
    )
    if raw["schema"] != SCHEMA or raw["sha256"] != declaration.sha256:
        raise ValueError("the frozen study declaration does not match its hash")
    return declaration


def _proposal(draft: Draft, review: Review, verdict: Verdict | None) -> Proposal:
    fields = {key: value for key, value in asdict(draft).items() if key != "prompt_sha256"}
    return Proposal(**fields, review=review, verdict=verdict)


def record_draft(run: Path, draft: Draft) -> None:
    declaration = _declaration(run)
    if not _ID.fullmatch(draft.proposal_id):
        raise ValueError("expected a lowercase proposal identifier of at most 64 characters")
    if (draft.arm == "model") != (draft.prompt_sha256 is not None):
        raise ValueError(f"{draft.proposal_id}: model drafts, and only they, record the checked prompt hash")
    if draft.prompt_sha256 is not None and not _SHA256.fullmatch(draft.prompt_sha256):
        raise ValueError(f"{draft.proposal_id} has a malformed prompt hash")
    check_proposal(declaration, _proposal(draft, "rejected", None))
    publish(run / "trials" / f"{draft.proposal_id}.draft.json", asdict(draft))


def _draft(path: Path) -> Draft:
    fields = json.loads(path.read_text())
    return Draft(**{**fields, "cost_usd": Decimal(fields["cost_usd"])})


def record_review(run: Path, proposal_id: str, review: Review, verdict: Verdict | None) -> None:
    if not _ID.fullmatch(proposal_id):
        raise ValueError("expected a lowercase proposal identifier of at most 64 characters")
    draft = _draft(run / "trials" / f"{proposal_id}.draft.json")
    check_proposal(_declaration(run), _proposal(draft, review, verdict))
    publish(run / "trials" / f"{proposal_id}.review.json", {"review": review, "verdict": verdict})


def load_proposals(run: Path) -> tuple[Proposal, ...]:
    proposals = []
    unreviewed = []
    for path in sorted((run / "trials").glob("*.draft.json")):
        draft = _draft(path)
        outcome = path.with_name(f"{draft.proposal_id}.review.json")
        if not outcome.exists():
            unreviewed.append(draft.proposal_id)
            continue
        raw = json.loads(outcome.read_text())
        proposals.append(_proposal(draft, raw["review"], raw["verdict"]))
    if unreviewed:
        raise ValueError(f"{len(unreviewed)} drafted trial(s) await review: {', '.join(unreviewed)}")
    return tuple(proposals)


def evaluate_proposer_ledger(run: Path) -> ProposerStudyReport:
    report = evaluate_proposer_study(_declaration(run), load_proposals(run))
    publish(run / "report.json", {"schema": SCHEMA, **asdict(report)})
    return report
