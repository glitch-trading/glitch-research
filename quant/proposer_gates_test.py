from __future__ import annotations

from dataclasses import replace

import pytest

from quant.proposer_gates import GateRun, check_gate_parity
from quant.proposer_trial import Proposal
from quant.proposer_trial_test import _study

GATES = "ab" * 32
STUDY = _study(2, 1, 0, model_rejected=3)


def _runs(proposals: tuple[Proposal, ...] = STUDY) -> tuple[GateRun, ...]:
    return tuple(
        GateRun(p.proposal_id, GATES, 10_000, 20_000, p.verdict)
        for p in proposals
        if p.review == "accepted" and p.verdict is not None
    )


def _swap(runs: tuple[GateRun, ...], proposal_id: str, **changes: object) -> tuple[GateRun, ...]:
    return tuple(replace(r, **changes) if r.proposal_id == proposal_id else r for r in runs)  # type: ignore[arg-type]


def test_accepts_every_arm_through_the_same_gates_and_window() -> None:
    check_gate_parity(STUDY, _runs())


def test_accepts_a_study_where_nothing_was_accepted() -> None:
    rejected = tuple(replace(p, review="rejected", verdict=None) for p in STUDY)
    check_gate_parity(rejected, ())


@pytest.mark.parametrize(
    "changes",
    [{"gates_sha256": "cd" * 32}, {"window_start_ms": 9_000}, {"window_end_ms": 21_000}],
)
def test_rejects_a_control_run_under_different_gates_or_window(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="same gates and window"):
        check_gate_parity(STUDY, _swap(_runs(), "random-0", **changes))


def test_rejects_an_accepted_proposal_with_no_gate_run() -> None:
    runs = tuple(r for r in _runs() if r.proposal_id != "human-0")
    with pytest.raises(ValueError, match="1 accepted proposal.*no gate run: human-0"):
        check_gate_parity(STUDY, runs)


def test_rejects_a_gate_run_for_a_rejected_or_unknown_proposal() -> None:
    rejected = next(p for p in STUDY if p.review == "rejected")
    for proposal_id in (rejected.proposal_id, "model-99"):
        runs = (*_runs(), GateRun(proposal_id, GATES, 10_000, 20_000, "failed"))
        with pytest.raises(ValueError, match="without an accepted proposal"):
            check_gate_parity(STUDY, runs)


def test_rejects_a_repeated_gate_run() -> None:
    runs = _runs()
    with pytest.raises(ValueError, match="at most one gate run"):
        check_gate_parity(STUDY, (*runs, replace(runs[0], verdict="failed")))


def test_rejects_a_recorded_verdict_that_differs_from_the_gate_run() -> None:
    with pytest.raises(ValueError, match="verdict differs"):
        check_gate_parity(STUDY, _swap(_runs(), "model-0", verdict="failed"))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"gates_sha256": "AB" * 32}, "malformed gates hash"),
        ({"gates_sha256": ""}, "malformed gates hash"),
        ({"window_end_ms": 10_000}, "empty or malformed window"),
        ({"window_start_ms": 10_000.0}, "empty or malformed window"),
    ],
)
def test_rejects_malformed_gate_runs(changes: dict[str, object], match: str) -> None:
    runs = tuple(replace(r, **changes) for r in _runs())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=match):
        check_gate_parity(STUDY, runs)


def test_rejects_duplicate_proposal_identifiers() -> None:
    with pytest.raises(ValueError, match="unique proposal identifiers"):
        check_gate_parity((*STUDY, STUDY[0]), _runs())
