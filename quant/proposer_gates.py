from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from quant.proposer_trial import Arm, Proposal, Verdict

_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class GateRun:
    proposal_id: str
    arm: Arm
    gates_sha256: str
    window_start_ms: int
    window_end_ms: int
    verdict: Verdict


def check_gate_run(p: Proposal | None, r: GateRun) -> None:
    if p is None or p.review != "accepted":
        raise ValueError(f"{r.proposal_id} entered the gates without an accepted proposal")
    if r.arm != p.arm:
        raise ValueError(f"{r.proposal_id}: the gate run names a different arm than the proposal")
    if r.verdict != p.verdict:
        raise ValueError(f"{r.proposal_id}: the recorded verdict differs from the gate run's")
    check_gate_fields(r)


def check_gate_fields(r: GateRun) -> None:
    if not _SHA256.fullmatch(r.gates_sha256):
        raise ValueError(f"{r.proposal_id} has a malformed gates hash")
    if not (type(r.window_start_ms) is int and type(r.window_end_ms) is int and r.window_start_ms < r.window_end_ms):
        raise ValueError(f"{r.proposal_id} has an empty or malformed window")


def check_same_gates(runs: Iterable[GateRun]) -> None:
    if len({(r.gates_sha256, r.window_start_ms, r.window_end_ms) for r in runs}) > 1:
        raise ValueError("the arms did not all run through the same gates and window")


def check_gate_parity(proposals: tuple[Proposal, ...], runs: tuple[GateRun, ...]) -> None:
    by_id = {p.proposal_id: p for p in proposals}
    if len(by_id) != len(proposals):
        raise ValueError("expected unique proposal identifiers")
    if len({r.proposal_id for r in runs}) != len(runs):
        raise ValueError("expected at most one gate run per proposal")
    for r in runs:
        check_gate_run(by_id.get(r.proposal_id), r)
    ran = {r.proposal_id for r in runs}
    missing = [p.proposal_id for p in proposals if p.review == "accepted" and p.proposal_id not in ran]
    if missing:
        raise ValueError(f"{len(missing)} accepted proposal(s) have no gate run: {', '.join(missing)}")
    check_same_gates(runs)
