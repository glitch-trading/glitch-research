from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from dataclasses import fields as dataclass_fields
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any, get_args

from quant._json import fields, json_line, publish
from quant.proposer_gates import GateRun, check_gate_run, check_same_gates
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

SCHEMA = "proposer-study-v2"
_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GATE_RUN_FIELDS = {field.name for field in dataclass_fields(GateRun)}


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


def _read_declaration(run: Path) -> tuple[bytes, dict[str, Any]]:
    data = (run / "declaration.json").read_bytes()
    raw = json.loads(data)
    if raw.get("schema") != SCHEMA:
        raise ValueError(f"the study ledger uses schema {raw.get('schema')!r}, but this version reads {SCHEMA!r}")
    return data, raw


def _declaration(run: Path) -> ProposerStudyDeclaration:
    raw = _read_declaration(run)[1]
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
    if raw["sha256"] != declaration.sha256:
        raise ValueError("the frozen study declaration does not match its hash")
    return declaration


def _proposal(draft: Draft, review: Review, verdict: Verdict | None) -> Proposal:
    fields = {key: value for key, value in asdict(draft).items() if key != "prompt_sha256"}
    return Proposal(**fields, review=review, verdict=verdict)


def _chain(run: Path) -> tuple[list[dict[str, Any]], str]:
    head = sha256(_read_declaration(run)[0]).hexdigest()
    entries = []
    for seq, path in enumerate(sorted((run / "trials").glob("*.json"))):
        data = path.read_bytes()
        entry = json.loads(data)
        if path.name != f"{seq:06d}.json" or entry["seq"] != seq or entry["prev"] != head:
            raise ValueError(f"the trial ledger chain breaks at entry {seq}")
        head = sha256(data).hexdigest()
        entries.append(entry)
    return entries, head


def _draft(entry: dict[str, Any]) -> Draft:
    raw: Any = entry.get("draft")
    try:
        fields(raw, *(field.name for field in dataclass_fields(Draft)))
        if not isinstance(raw["proposal_id"], str) or not isinstance(raw["cost_usd"], str):
            raise ValueError("expected a string proposal identifier and Decimal cost")
        return Draft(**{**raw, "cost_usd": Decimal(raw["cost_usd"])})
    except (ValueError, InvalidOperation) as error:
        raise ValueError(f"trial ledger entry {entry['seq']} has a malformed draft: {error}") from None


def _drafts(entries: list[dict[str, Any]]) -> dict[str, Draft]:
    return {draft.proposal_id: draft for draft in (_draft(e) for e in entries if e["kind"] == "draft")}


def _review(entry: dict[str, Any]) -> tuple[str, Review, Verdict | None]:
    proposal_id: Any = entry.get("proposal_id")
    review: Any = entry.get("review")
    verdict: Any = entry.get("verdict")
    if (
        not isinstance(proposal_id, str)
        or review not in get_args(Review)
        or verdict not in (None, *get_args(Verdict))
        or "verdict" not in entry
    ):
        raise ValueError(f"trial ledger entry {entry['seq']} has a malformed review")
    return proposal_id, review, verdict


def _reviews(entries: list[dict[str, Any]]) -> dict[str, tuple[Review, Verdict | None]]:
    return {
        proposal_id: (review, verdict)
        for proposal_id, review, verdict in (_review(e) for e in entries if e["kind"] == "review")
    }


def _gate_run(entry: dict[str, Any]) -> GateRun:
    fields = entry.get("gate_run")
    if not isinstance(fields, dict) or fields.keys() != _GATE_RUN_FIELDS or not isinstance(fields["proposal_id"], str):
        raise ValueError(f"trial ledger entry {entry['seq']} has a malformed gate run")
    return GateRun(**fields)


def _gate_runs(entries: list[dict[str, Any]]) -> dict[str, GateRun]:
    return {run.proposal_id: run for run in (_gate_run(e) for e in entries if e["kind"] == "gate_run")}


def _reviewed(entries: list[dict[str, Any]]) -> dict[str, Proposal]:
    drafts = _drafts(entries)
    return {proposal_id: _proposal(drafts[proposal_id], *review) for proposal_id, review in _reviews(entries).items()}


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


Ledger = tuple[list[dict[str, Any]], str, str | None]


def _ledger(run: Path) -> Ledger:
    entries, head = _chain(run)
    seen: set[tuple[str, str]] = set()
    report_sha256: str | None = None
    for entry in entries:
        kind = entry.get("kind")
        if report_sha256 is not None:
            raise ValueError(f"trial ledger entry {entry['seq']} follows the scored entry")
        if kind == "draft":
            proposal_id = _draft(entry).proposal_id
        elif kind == "review":
            proposal_id = _review(entry)[0]
            if ("draft", proposal_id) not in seen:
                raise ValueError(f"the review of {proposal_id!r} has no earlier draft")
        elif kind == "gate_run":
            proposal_id = _gate_run(entry).proposal_id
            if ("review", proposal_id) not in seen:
                raise ValueError(f"the gate run of {proposal_id!r} has no earlier review")
        elif kind == "scored":
            report_sha256 = entry.get("report_sha256")
            if not isinstance(report_sha256, str) or not _SHA256.fullmatch(report_sha256):
                raise ValueError(f"trial ledger entry {entry['seq']} has a malformed report hash")
            continue
        else:
            raise ValueError(f"trial ledger entry {entry['seq']} has unknown kind {kind!r}")
        if (kind, proposal_id) in seen:
            raise ValueError("the trial ledger repeats a draft, review or gate run")
        seen.add((kind, proposal_id))
    return entries, head, report_sha256


def _append(run: Path, ledger: Ledger, entry: dict[str, object]) -> None:
    entries, head, report_sha256 = ledger
    if report_sha256 is not None:
        raise ValueError("the study is already scored, so its ledger is closed")
    seq = len(entries)
    publish(run / "trials" / f"{seq:06d}.json", {"seq": seq, "prev": head, "recorded_at_ms": _now_ms(), **entry})


def record_draft(run: Path, draft: Draft) -> None:
    declaration = _declaration(run)
    if not _ID.fullmatch(draft.proposal_id):
        raise ValueError("expected a lowercase proposal identifier of at most 64 characters")
    if (draft.arm == "model") != (draft.prompt_sha256 is not None):
        raise ValueError(f"{draft.proposal_id}: model drafts, and only they, record the checked prompt hash")
    if draft.prompt_sha256 is not None and not _SHA256.fullmatch(draft.prompt_sha256):
        raise ValueError(f"{draft.proposal_id} has a malformed prompt hash")
    check_proposal(declaration, _proposal(draft, "rejected", None))
    if draft.drafted_at_ms > _now_ms():
        raise ValueError(f"{draft.proposal_id} is dated in the future")
    ledger = _ledger(run)
    if draft.proposal_id in _drafts(ledger[0]):
        raise ValueError(f"{draft.proposal_id} is already recorded")
    _append(run, ledger, {"kind": "draft", "draft": asdict(draft)})


def record_review(run: Path, proposal_id: str, review: Review, verdict: Verdict | None) -> None:
    ledger = _ledger(run)
    draft = _drafts(ledger[0]).get(proposal_id)
    if draft is None:
        raise ValueError(f"{proposal_id!r} has no recorded draft")
    if proposal_id in _reviews(ledger[0]):
        raise ValueError(f"{proposal_id} is already reviewed")
    check_proposal(_declaration(run), _proposal(draft, review, verdict))
    _append(run, ledger, {"kind": "review", "proposal_id": proposal_id, "review": review, "verdict": verdict})


def record_gate_run(run: Path, gate_run: GateRun) -> None:
    ledger = _ledger(run)
    recorded = _gate_runs(ledger[0])
    if gate_run.proposal_id in recorded:
        raise ValueError(f"{gate_run.proposal_id} already has a gate run")
    check_gate_run(_reviewed(ledger[0]).get(gate_run.proposal_id), gate_run)
    check_same_gates((*recorded.values(), gate_run))
    _append(run, ledger, {"kind": "gate_run", "gate_run": asdict(gate_run)})


def _report(
    run: Path, proposals: tuple[Proposal, ...], gate_runs: tuple[GateRun, ...], head: str
) -> tuple[ProposerStudyReport, dict[str, object]]:
    report = evaluate_proposer_study(_declaration(run), proposals, gate_runs)
    return report, {"schema": SCHEMA, "ledger_head_sha256": head, **asdict(report)}


def _load(run: Path) -> tuple[tuple[Proposal, ...], tuple[GateRun, ...], Ledger]:
    ledger = _ledger(run)
    entries, _, report_sha256 = ledger
    report = run / "report.json"
    if report_sha256 is None and report.exists():
        raise ValueError("report.json exists but the trial ledger has no scored entry")
    drafts, reviews, gate_runs = _drafts(entries), _reviews(entries), _gate_runs(entries)
    unreviewed = [proposal_id for proposal_id in drafts if proposal_id not in reviews]
    if unreviewed:
        raise ValueError(f"{len(unreviewed)} drafted trial(s) await review: {', '.join(unreviewed)}")
    proposals = tuple(_proposal(draft, *reviews[proposal_id]) for proposal_id, draft in drafts.items())
    if report_sha256 is not None:
        # keep: rebuilding catches a report edited together with the hash in the unchained tail entry
        rebuilt = json_line(_report(run, proposals, tuple(gate_runs.values()), entries[-1]["prev"])[1])
        if not report.exists() or report.read_bytes() != rebuilt or sha256(rebuilt).hexdigest() != report_sha256:
            raise ValueError("the published report does not match the scored ledger entry")
    return proposals, tuple(gate_runs.values()), ledger


def load_proposals(run: Path) -> tuple[Proposal, ...]:
    return _load(run)[0]


def load_gate_runs(run: Path) -> tuple[GateRun, ...]:
    return _load(run)[1]


def evaluate_proposer_ledger(run: Path) -> ProposerStudyReport:
    proposals, gate_runs, ledger = _load(run)
    report, payload = _report(run, proposals, gate_runs, ledger[1])
    _append(run, ledger, {"kind": "scored", "report_sha256": sha256(json_line(payload)).hexdigest()})
    publish(run / "report.json", payload)
    return report
