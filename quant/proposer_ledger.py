from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from dataclasses import fields as dataclass_fields
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any

from quant._json import publish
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


def _drafts(entries: list[dict[str, Any]]) -> dict[str, Draft]:
    return {
        e["draft"]["proposal_id"]: Draft(**{**e["draft"], "cost_usd": Decimal(e["draft"]["cost_usd"])})
        for e in entries
        if e["kind"] == "draft"
    }


def _reviews(entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {e["proposal_id"]: e for e in entries if e["kind"] == "review"}


def _gate_run(entry: dict[str, Any]) -> GateRun:
    fields = entry.get("gate_run")
    if not isinstance(fields, dict) or fields.keys() != _GATE_RUN_FIELDS:
        raise ValueError(f"trial ledger entry {entry['seq']} has a malformed gate run")
    return GateRun(**fields)


def _gate_runs(entries: list[dict[str, Any]]) -> dict[str, GateRun]:
    return {run.proposal_id: run for run in (_gate_run(e) for e in entries if e["kind"] == "gate_run")}


def _reviewed(entries: list[dict[str, Any]]) -> dict[str, Proposal]:
    drafts = _drafts(entries)
    return {
        proposal_id: _proposal(drafts[proposal_id], review["review"], review["verdict"])
        for proposal_id, review in _reviews(entries).items()
    }


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def _append(run: Path, entries: list[dict[str, Any]], head: str, entry: dict[str, object]) -> None:
    if (run / "report.json").exists():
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
    entries, head = _chain(run)
    if draft.proposal_id in _drafts(entries):
        raise ValueError(f"{draft.proposal_id} is already recorded")
    _append(run, entries, head, {"kind": "draft", "draft": asdict(draft)})


def record_review(run: Path, proposal_id: str, review: Review, verdict: Verdict | None) -> None:
    entries, head = _chain(run)
    draft = _drafts(entries).get(proposal_id)
    if draft is None:
        raise ValueError(f"{proposal_id!r} has no recorded draft")
    if proposal_id in _reviews(entries):
        raise ValueError(f"{proposal_id} is already reviewed")
    check_proposal(_declaration(run), _proposal(draft, review, verdict))
    _append(run, entries, head, {"kind": "review", "proposal_id": proposal_id, "review": review, "verdict": verdict})


def record_gate_run(run: Path, gate_run: GateRun) -> None:
    entries, head = _ledger(run)
    recorded = _gate_runs(entries)
    if gate_run.proposal_id in recorded:
        raise ValueError(f"{gate_run.proposal_id} already has a gate run")
    check_gate_run(_reviewed(entries).get(gate_run.proposal_id), gate_run)
    check_same_gates((*recorded.values(), gate_run))
    _append(run, entries, head, {"kind": "gate_run", "gate_run": asdict(gate_run)})


def _ledger(run: Path) -> tuple[list[dict[str, Any]], str]:
    entries, head = _chain(run)
    drafted: set[str] = set()
    reviewed: set[str] = set()
    for entry in entries:
        if entry["kind"] == "draft":
            drafted.add(entry["draft"]["proposal_id"])
        elif entry["kind"] == "review":
            if entry["proposal_id"] not in drafted:
                raise ValueError(f"the review of {entry['proposal_id']!r} has no earlier draft")
            reviewed.add(entry["proposal_id"])
        elif entry["kind"] != "gate_run":
            raise ValueError(f"trial ledger entry {entry['seq']} has unknown kind {entry['kind']!r}")
        elif _gate_run(entry).proposal_id not in reviewed:
            raise ValueError(f"the gate run of {entry['gate_run']['proposal_id']!r} has no earlier review")
    if len(_drafts(entries)) + len(_reviews(entries)) + len(_gate_runs(entries)) != len(entries):
        raise ValueError("the trial ledger repeats a draft, review or gate run")
    return entries, head


def _load(run: Path) -> tuple[tuple[Proposal, ...], tuple[GateRun, ...], str]:
    entries, head = _ledger(run)
    drafts, reviews, gate_runs = _drafts(entries), _reviews(entries), _gate_runs(entries)
    report = run / "report.json"
    if report.exists() and json.loads(report.read_text())["ledger_head_sha256"] != head:
        raise ValueError("the trial ledger no longer matches its published report")
    unreviewed = [proposal_id for proposal_id in drafts if proposal_id not in reviews]
    if unreviewed:
        raise ValueError(f"{len(unreviewed)} drafted trial(s) await review: {', '.join(unreviewed)}")
    proposals = tuple(
        _proposal(draft, reviews[proposal_id]["review"], reviews[proposal_id]["verdict"])
        for proposal_id, draft in drafts.items()
    )
    return proposals, tuple(gate_runs.values()), head


def load_proposals(run: Path) -> tuple[Proposal, ...]:
    return _load(run)[0]


def load_gate_runs(run: Path) -> tuple[GateRun, ...]:
    return _load(run)[1]


def evaluate_proposer_ledger(run: Path) -> ProposerStudyReport:
    proposals, gate_runs, head = _load(run)
    report = evaluate_proposer_study(_declaration(run), proposals, gate_runs)
    publish(run / "report.json", {"schema": SCHEMA, "ledger_head_sha256": head, **asdict(report)})
    return report
