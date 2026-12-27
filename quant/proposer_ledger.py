from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from dataclasses import fields as dataclass_fields
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any, TypeVar, get_args

from quant._json import fields, json_line, milliseconds, nonempty_text, publish, string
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
_ENTRY_FIELDS = ("seq", "prev", "recorded_at_ms", "kind")
_T = TypeVar("_T")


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


def _body(entry: dict[str, Any], *names: str) -> tuple[object, ...]:
    values = fields(entry, *_ENTRY_FIELDS, *names)
    milliseconds(entry["recorded_at_ms"])
    return values[len(_ENTRY_FIELDS) :]


def _malformed(entry: dict[str, Any], what: str, error: ValueError) -> ValueError:
    return ValueError(f"trial ledger entry {entry['seq']} has a malformed {what}: {error}")


def _optional(parse: Callable[[object], _T], value: object) -> _T | None:
    return None if value is None else parse(value)


def _literal(value: object, literal: object) -> Any:
    if value not in get_args(literal):
        raise ValueError(f"expected one of {', '.join(get_args(literal))}, not {value!r}")
    return value


def _text(value: object) -> str:
    nonempty_text(value)
    return string(value)


def _sha256(value: object) -> str:
    if not _SHA256.fullmatch(string(value)):
        raise ValueError("expected a lowercase sha256 hex digest")
    return string(value)


def _count(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer count")
    return value


def _cost(value: object) -> Decimal:
    try:
        cost = Decimal(string(value))
    except InvalidOperation:
        raise ValueError(f"expected a Decimal cost string, not {value!r}") from None
    if not cost.is_finite() or cost < 0:
        raise ValueError(f"expected a finite nonnegative Decimal cost, not {value!r}")
    return cost


def _draft(entry: dict[str, Any]) -> Draft:
    try:
        (raw,) = _body(entry, "draft")
        proposal_id, arm, drafted_at_ms, hypothesis, mechanism, falsifier, model, tokens, cost_usd, prompt_sha256 = (
            fields(raw, *(field.name for field in dataclass_fields(Draft)))
        )
        return Draft(
            string(proposal_id),
            _literal(arm, Arm),
            milliseconds(drafted_at_ms),
            _text(hypothesis),
            _text(mechanism),
            _text(falsifier),
            _optional(string, model),
            _count(tokens),
            _cost(cost_usd),
            _optional(_sha256, prompt_sha256),
        )
    except ValueError as error:
        raise _malformed(entry, "draft", error) from None


def _drafts(entries: list[dict[str, Any]]) -> dict[str, Draft]:
    return {draft.proposal_id: draft for draft in (_draft(e) for e in entries if e["kind"] == "draft")}


def _review(entry: dict[str, Any]) -> tuple[str, Review, Verdict | None]:
    try:
        proposal_id, review, verdict = _body(entry, "proposal_id", "review", "verdict")
        return string(proposal_id), _literal(review, Review), None if verdict is None else _literal(verdict, Verdict)
    except ValueError as error:
        raise _malformed(entry, "review", error) from None


def _reviews(entries: list[dict[str, Any]]) -> dict[str, tuple[Review, Verdict | None]]:
    return {
        proposal_id: (review, verdict)
        for proposal_id, review, verdict in (_review(e) for e in entries if e["kind"] == "review")
    }


def _gate_run(entry: dict[str, Any]) -> GateRun:
    try:
        (raw,) = _body(entry, "gate_run")
        proposal_id, arm, gates_sha256, window_start_ms, window_end_ms, verdict = fields(
            raw, *(field.name for field in dataclass_fields(GateRun))
        )
        return GateRun(
            string(proposal_id),
            _literal(arm, Arm),
            _sha256(gates_sha256),
            milliseconds(window_start_ms),
            milliseconds(window_end_ms),
            _literal(verdict, Verdict),
        )
    except ValueError as error:
        raise _malformed(entry, "gate run", error) from None


def _gate_runs(entries: list[dict[str, Any]]) -> dict[str, GateRun]:
    return {run.proposal_id: run for run in (_gate_run(e) for e in entries if e["kind"] == "gate_run")}


_PARSERS: dict[str, Callable[[dict[str, Any]], object]] = {"draft": _draft, "review": _review, "gate_run": _gate_run}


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
            try:
                report_sha256 = _sha256(*_body(entry, "report_sha256"))
            except ValueError as error:
                raise _malformed(entry, "report hash", error) from None
            continue
        else:
            raise ValueError(f"trial ledger entry {entry['seq']} has unknown kind {kind!r}")
        if (kind, proposal_id) in seen:
            raise ValueError("the trial ledger repeats a draft, review or gate run")
        seen.add((kind, proposal_id))
    if report_sha256 is None and (run / "report.json").exists():
        raise ValueError("report.json exists but the trial ledger has no scored entry")
    return entries, head, report_sha256


def _append(run: Path, ledger: Ledger, entry: dict[str, object]) -> None:
    entries, head, report_sha256 = ledger
    if report_sha256 is not None:
        raise ValueError("the study is already scored, so its ledger is closed")
    seq = len(entries)
    outgoing = json.loads(json_line({"seq": seq, "prev": head, "recorded_at_ms": _now_ms(), **entry}))
    if outgoing["kind"] in _PARSERS:
        _PARSERS[outgoing["kind"]](outgoing)
    publish(run / "trials" / f"{seq:06d}.json", outgoing)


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
