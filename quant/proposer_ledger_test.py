from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from dataclasses import asdict, replace
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import pytest

from quant import proposer_ledger
from quant._json import publish
from quant.proposer_ledger import (
    Draft,
    declare_proposer_study,
    evaluate_proposer_ledger,
    load_gate_runs,
    load_proposals,
    record_draft,
    record_gate_run,
    record_review,
)
from quant.proposer_gates import GateRun
from quant.proposer_report import render_proposer_report
from quant.proposer_trial import Arm, ProposerStudyReport, check_prompt, evaluate_proposer_study
from quant.proposer_trial_test import DECLARATION, GATES

PROMPT_SHA256 = check_prompt("propose one funding drift study", ("held-out sharpe",))


def _draft(arm: Arm, index: int) -> Draft:
    is_model = arm == "model"
    return Draft(
        proposal_id=f"{arm}-{index}",
        arm=arm,
        drafted_at_ms=2_000,
        hypothesis="drift persists after a funding print",
        mechanism="slow hedging demand",
        falsifier="no drift in the next six hours",
        model="model-a" if is_model else None,
        tokens=1_000 if is_model else 0,
        cost_usd=Decimal("0.25") if is_model else Decimal(0),
        prompt_sha256=PROMPT_SHA256 if is_model else None,
    )


def _anchors(run: Path) -> Path:
    return run.parent / "anchors.jsonl"


@pytest.fixture
def run(tmp_path: Path) -> Path:
    path = tmp_path / "study"
    declare_proposer_study(path, DECLARATION)
    return path


def _gate_run(arm: Arm, index: int, verdict: str) -> GateRun:
    return GateRun(f"{arm}-{index}", arm, GATES, 10_000, 20_000, verdict)  # type: ignore[arg-type]


def _fill(run: Path, passed: dict[Arm, int], rejected: int = 0, skip: str | None = None) -> None:
    for arm, wins in passed.items():
        for index in range(DECLARATION.trials_per_arm):
            record_draft(run, _anchors(run), _draft(arm, index))
            if arm == "model" and index >= DECLARATION.trials_per_arm - rejected:
                record_review(run, _anchors(run), f"{arm}-{index}", "rejected", None)
                continue
            verdict = "passed" if index < wins else "failed"
            record_review(run, _anchors(run), f"{arm}-{index}", "accepted", verdict)  # type: ignore[arg-type]
            if f"{arm}-{index}" != skip:
                record_gate_run(run, _anchors(run), _gate_run(arm, index, verdict))


def _score(run: Path) -> ProposerStudyReport:
    return evaluate_proposer_ledger(run, _anchors(run))


def test_ledger_report_matches_in_memory_scoring(run: Path) -> None:
    _fill(run, {"model": 3, "human": 1, "random": 0}, rejected=4)

    report = _score(run)

    assert report == evaluate_proposer_study(
        DECLARATION, load_proposals(run, _anchors(run)), load_gate_runs(run, _anchors(run))
    )
    model = report.arms[0]
    assert (model.trials, model.accepted, model.validated) == (10, 6, 3)
    assert model.cost_usd == Decimal("2.50")
    published = json.loads((run / "report.json").read_text())
    assert published["declaration_sha256"] == DECLARATION.sha256
    assert published["decision"] == report.decision
    assert published["arms"][0]["cost_usd"] == "2.50"
    assert published["gate_runs"][0] == {
        "proposal_id": "model-0",
        "arm": "model",
        "gates_sha256": GATES,
        "window_start_ms": 10_000,
        "window_end_ms": 20_000,
        "verdict": "passed",
    }


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"gates_sha256": "cd" * 32}, "same gates and window"),
        ({"window_end_ms": 21_000}, "same gates and window"),
        ({"verdict": "passed"}, "recorded verdict differs"),
        ({"arm": "human"}, "names a different arm"),
        ({"gates_sha256": "AB" * 32}, "malformed gates hash"),
    ],
)
def test_a_gate_run_under_different_gates_is_not_recorded(run: Path, changes: dict[str, object], message: str) -> None:
    _fill(run, {"model": 3, "human": 1, "random": 0}, skip="random-0")
    entries = sorted((run / "trials").iterdir())

    with pytest.raises(ValueError, match=message):
        record_gate_run(run, _anchors(run), replace(_gate_run("random", 0, "failed"), **changes))  # type: ignore[arg-type]
    assert sorted((run / "trials").iterdir()) == entries
    record_gate_run(run, _anchors(run), _gate_run("random", 0, "failed"))
    _score(run)


def test_scoring_refuses_an_accepted_trial_with_no_gate_run(run: Path) -> None:
    _fill(run, {"model": 3, "human": 1, "random": 0}, skip="human-0")

    with pytest.raises(ValueError, match="1 accepted proposal.*no gate run: human-0"):
        _score(run)
    assert not (run / "report.json").exists()


def test_a_gate_run_needs_an_accepted_review(run: Path) -> None:
    record_draft(run, _anchors(run), _draft("human", 0))
    with pytest.raises(ValueError, match="human-0 entered the gates without an accepted proposal"):
        record_gate_run(run, _anchors(run), _gate_run("human", 0, "failed"))
    record_draft(run, _anchors(run), _draft("model", 0))
    record_review(run, _anchors(run), "model-0", "rejected", None)
    with pytest.raises(ValueError, match="model-0 entered the gates without an accepted proposal"):
        record_gate_run(run, _anchors(run), _gate_run("model", 0, "failed"))
    assert len(list((run / "trials").iterdir())) == 3


def test_a_gate_run_cannot_be_recorded_twice(run: Path) -> None:
    record_draft(run, _anchors(run), _draft("human", 0))
    record_review(run, _anchors(run), "human-0", "accepted", "failed")
    record_gate_run(run, _anchors(run), _gate_run("human", 0, "failed"))

    with pytest.raises(ValueError, match="human-0 already has a gate run"):
        record_gate_run(run, _anchors(run), _gate_run("human", 0, "failed"))


def test_an_edited_gate_run_breaks_the_chain(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    gate_run = _entry(run, 2)
    raw = json.loads(gate_run.read_text())
    assert raw["kind"] == "gate_run"
    gate_run.write_text(json.dumps({**raw, "gate_run": {**raw["gate_run"], "gates_sha256": "cd" * 32}}))

    with pytest.raises(ValueError, match="chain breaks at entry 3"):
        _score(run)


def test_a_forged_gate_run_under_other_gates_blocks_scoring(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0}, skip="random-9")
    _forge(run, {"kind": "gate_run", "gate_run": asdict(replace(_gate_run("random", 9, "failed"), window_end_ms=1))})

    with pytest.raises(ValueError, match="random-9 has an empty or malformed window"):
        _score(run)
    assert not (run / "report.json").exists()


def test_the_in_memory_path_renders_the_ledger_gates(run: Path) -> None:
    _fill(run, {"model": 8, "human": 1, "random": 0})
    report = evaluate_proposer_study(
        DECLARATION, load_proposals(run, _anchors(run)), load_gate_runs(run, _anchors(run))
    )

    assert report == _score(run)
    assert f"- gates sha256: `{GATES}`" in render_proposer_report(DECLARATION, report)


def test_unreviewed_draft_blocks_scoring(run: Path) -> None:
    _fill(run, {"model": 2, "human": 1, "random": 0})
    record_draft(run, _anchors(run), _draft("model", 99))

    with pytest.raises(ValueError, match="1 drafted trial\\(s\\) await review: model-99"):
        _score(run)
    assert not (run / "report.json").exists()


def test_extra_reviewed_draft_still_counts(run: Path) -> None:
    _fill(run, {"model": 2, "human": 1, "random": 0})
    record_draft(run, _anchors(run), _draft("model", 99))
    record_review(run, _anchors(run), "model-99", "rejected", None)

    with pytest.raises(ValueError, match="exactly 10 trials in the model arm"):
        _score(run)


def test_drafts_and_reviews_cannot_be_rewritten(run: Path) -> None:
    record_draft(run, _anchors(run), _draft("human", 0))
    record_review(run, _anchors(run), "human-0", "accepted", "failed")
    before = {path.name: path.read_bytes() for path in (run / "trials").iterdir()}

    with pytest.raises(ValueError, match="human-0 is already recorded"):
        record_draft(run, _anchors(run), replace(_draft("human", 0), falsifier="something easier"))
    with pytest.raises(ValueError, match="human-0 is already reviewed"):
        record_review(run, _anchors(run), "human-0", "accepted", "passed")
    with pytest.raises(FileExistsError):
        publish(run / "trials" / "000001.json", {})
    assert {path.name: path.read_bytes() for path in (run / "trials").iterdir()} == before


def _entry(run: Path, seq: int) -> Path:
    return run / "trials" / f"{seq:06d}.json"


def test_edited_entry_breaks_the_chain(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    review = _entry(run, 1)
    raw = json.loads(review.read_text())
    assert (raw["proposal_id"], raw["verdict"]) == ("model-0", "failed")
    review.write_text(json.dumps({**raw, "verdict": "passed"}))

    with pytest.raises(ValueError, match="chain breaks at entry 2"):
        _score(run)
    with pytest.raises(ValueError, match="chain breaks at entry 2"):
        record_draft(run, _anchors(run), _draft("human", 99))


def test_deleted_entries_break_the_chain(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    for seq in range(3):
        _entry(run, seq).unlink()

    with pytest.raises(ValueError, match="chain breaks at entry 0"):
        record_draft(run, _anchors(run), _draft("model", 0))


def test_report_pins_the_ledger_head(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    _score(run)
    last = sorted((run / "trials").iterdir())[-1]
    published = json.loads((run / "report.json").read_text())
    assert published["ledger_head_sha256"] == sha256(last.read_bytes()).hexdigest()

    raw = json.loads(last.read_text())
    last.write_text(json.dumps({**raw, "gate_run": {**raw["gate_run"], "verdict": "passed"}}))
    with pytest.raises(ValueError, match="does not end at its anchored head"):
        load_proposals(run, _anchors(run))


def test_report_must_name_the_anchored_head(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    _score(run)
    report = run / "report.json"
    report.write_text(json.dumps({**json.loads(report.read_text()), "ledger_head_sha256": "ab" * 32}))

    with pytest.raises(ValueError, match="no longer matches its published report"):
        load_proposals(run, _anchors(run))


def test_scoring_anchors_the_head_outside_the_run(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    _score(run)

    (anchor,) = [json.loads(line) for line in _anchors(run).read_text().splitlines()]
    assert anchor == {
        "schema": "proposer-anchor-v1",
        "genesis_sha256": sha256((run / "declaration.json").read_bytes()).hexdigest(),
        "head_sha256": json.loads((run / "report.json").read_text())["ledger_head_sha256"],
    }


def test_a_truncated_tail_is_rejected(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    _score(run)
    sorted((run / "trials").iterdir())[-1].unlink()
    (run / "report.json").unlink()
    entries = sorted((run / "trials").iterdir())

    with pytest.raises(ValueError, match="does not end at its anchored head"):
        record_draft(run, _anchors(run), _draft("human", 99))
    with pytest.raises(ValueError, match="does not end at its anchored head"):
        load_proposals(run, _anchors(run))
    assert sorted((run / "trials").iterdir()) == entries


def test_a_deleted_report_does_not_reopen_the_study(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    _score(run)
    (run / "report.json").unlink()

    with pytest.raises(ValueError, match="already scored"):
        record_draft(run, _anchors(run), _draft("human", 99))
    with pytest.raises(ValueError, match="already scored"):
        _score(run)


def test_a_scored_study_cannot_be_redeclared_elsewhere(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    _score(run)
    again = run.parent / "again"
    declare_proposer_study(again, DECLARATION)

    with pytest.raises(ValueError, match="does not end at its anchored head"):
        record_draft(again, _anchors(run), _draft("human", 0))


def test_a_report_without_an_anchor_is_rejected(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    _score(run)
    _anchors(run).unlink()

    with pytest.raises(ValueError, match="no anchored ledger head"):
        load_proposals(run, _anchors(run))


def test_the_anchor_log_must_live_outside_the_run(run: Path) -> None:
    with pytest.raises(ValueError, match="outside the run directory"):
        record_draft(run, run / "trials" / "anchors.jsonl", _draft("human", 0))
    assert list((run / "trials").iterdir()) == []


@pytest.mark.parametrize(
    "line",
    [
        "{}",
        "not json",
        '{"schema": "proposer-anchor-v1", "genesis_sha256": 1}',
        json.dumps({"schema": "proposer-anchor-v1", "genesis_sha256": "ab" * 32, "head_sha256": "cd" * 32, "x": 1}),
    ],
)
def test_a_malformed_anchor_log_is_rejected(run: Path, line: str) -> None:
    _anchors(run).write_text(line + "\n")

    with pytest.raises(ValueError, match="anchor log line 1 is malformed"):
        load_proposals(run, _anchors(run))


def test_a_study_anchored_twice_is_rejected(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    _score(run)
    anchors = _anchors(run)
    anchors.write_text(anchors.read_text() * 2)

    with pytest.raises(ValueError, match="anchored more than once"):
        load_proposals(run, anchors)


def test_ledger_is_closed_once_scored(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    _score(run)
    entries = sorted((run / "trials").iterdir())

    with pytest.raises(ValueError, match="already scored"):
        record_draft(run, _anchors(run), _draft("human", 99))
    assert sorted((run / "trials").iterdir()) == entries


def test_crash_before_link_does_not_wedge_the_path(tmp_path: Path) -> None:
    target = tmp_path / "record.json"
    crash = (
        "import os, sys; from pathlib import Path; from quant._json import publish;"
        "os.link = lambda *_: os._exit(3); publish(Path(sys.argv[1]), {'attempt': 1})"
    )
    assert subprocess.run([sys.executable, "-c", crash, str(target)]).returncode == 3
    assert not target.exists()
    assert [path.suffix for path in tmp_path.iterdir()] == [".pending"]

    publish(target, {"attempt": 2})
    assert json.loads(target.read_text()) == {"attempt": 2}


def test_publish_syncs_the_file_and_its_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    synced: list[bool] = []
    fsync = os.fsync

    def record(fd: int) -> None:
        synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        fsync(fd)

    monkeypatch.setattr(os, "fsync", record)

    publish(tmp_path / "record.json", {})

    assert synced == [False, True]


def test_report_is_published_once(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    _score(run)

    with pytest.raises(ValueError, match="already scored"):
        _score(run)
    assert len(_anchors(run).read_text().splitlines()) == 1


def test_study_cannot_be_declared_twice(run: Path) -> None:
    with pytest.raises(FileExistsError):
        declare_proposer_study(run, replace(DECLARATION, trials_per_arm=20))


def test_edited_declaration_is_rejected(run: Path) -> None:
    path = run / "declaration.json"
    raw = json.loads(path.read_text())
    raw["declaration"]["minimum_lift"] = "0"
    path.write_text(json.dumps(raw))

    with pytest.raises(ValueError, match="does not match its hash"):
        record_draft(run, _anchors(run), _draft("human", 0))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"proposal_id": "../escape"}, "lowercase proposal identifier"),
        ({"prompt_sha256": None}, "record the checked prompt hash"),
        ({"prompt_sha256": "abc"}, "malformed prompt hash"),
        ({"drafted_at_ms": 999}, "drafted before the study was declared"),
        ({"model": "model-z"}, "undeclared model"),
        ({"falsifier": " "}, "lacks a hypothesis, mechanism or falsifier"),
        ({"cost_usd": Decimal("Infinity")}, "invalid token or Decimal cost accounting"),
        ({"cost_usd": Decimal("NaN")}, "invalid token or Decimal cost accounting"),
        ({"drafted_at_ms": 10**15}, "dated in the future"),
    ],
)
def test_rejects_invalid_model_draft(run: Path, change: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        record_draft(run, _anchors(run), replace(_draft("model", 0), **change))  # type: ignore[arg-type]
    assert list((run / "trials").iterdir()) == []


def test_rejects_control_with_prompt_hash(run: Path) -> None:
    with pytest.raises(ValueError, match="record the checked prompt hash"):
        record_draft(run, _anchors(run), replace(_draft("human", 0), prompt_sha256=PROMPT_SHA256))


def test_rejects_inconsistent_review(run: Path) -> None:
    record_draft(run, _anchors(run), _draft("model", 0))

    with pytest.raises(ValueError, match="only accepted proposals enter the gates"):
        record_review(run, _anchors(run), "model-0", "rejected", "passed")
    with pytest.raises(ValueError, match="only accepted proposals enter the gates"):
        record_review(run, _anchors(run), "model-0", "accepted", None)
    assert not (run / "trials" / "model-0.review.json").exists()


@pytest.mark.parametrize("proposal_id", ["human-0", "../escape"])
def test_review_requires_a_recorded_draft(run: Path, proposal_id: str) -> None:
    with pytest.raises(ValueError, match="has no recorded draft"):
        record_review(run, _anchors(run), proposal_id, "accepted", "passed")
    assert list((run / "trials").iterdir()) == []


def _forge(run: Path, entry: dict[str, object]) -> None:
    trials = sorted((run / "trials").iterdir())
    prev = sha256((trials[-1] if trials else run / "declaration.json").read_bytes()).hexdigest()
    seq = len(trials)
    publish(_entry(run, seq), {"seq": seq, "prev": prev, "recorded_at_ms": 2_000, **entry})


def _review(proposal_id: str) -> dict[str, object]:
    return {"kind": "review", "proposal_id": proposal_id, "review": "accepted", "verdict": "failed"}


def test_review_without_a_draft_is_rejected(run: Path) -> None:
    _fill(run, {"model": 0, "human": 0, "random": 0})
    _forge(run, _review("human-99"))

    with pytest.raises(ValueError, match="'human-99' has no earlier draft"):
        _score(run)


def test_review_before_its_draft_is_rejected(run: Path) -> None:
    _forge(run, _review("human-0"))
    record_draft(run, _anchors(run), _draft("human", 0))

    with pytest.raises(ValueError, match="'human-0' has no earlier draft"):
        load_proposals(run, _anchors(run))


def test_duplicate_draft_is_rejected(run: Path) -> None:
    record_draft(run, _anchors(run), _draft("human", 0))
    _forge(run, {"kind": "draft", "draft": asdict(replace(_draft("human", 0), falsifier="something easier"))})

    with pytest.raises(ValueError, match="repeats a draft, review or gate run"):
        load_proposals(run, _anchors(run))


def test_duplicate_review_is_rejected(run: Path) -> None:
    record_draft(run, _anchors(run), _draft("human", 0))
    record_review(run, _anchors(run), "human-0", "accepted", "failed")
    _forge(run, {**_review("human-0"), "verdict": "passed"})

    with pytest.raises(ValueError, match="repeats a draft, review or gate run"):
        load_proposals(run, _anchors(run))


def test_gate_run_before_its_review_is_rejected(run: Path) -> None:
    record_draft(run, _anchors(run), _draft("human", 0))
    _forge(run, {"kind": "gate_run", "gate_run": asdict(_gate_run("human", 0, "failed"))})
    record_review(run, _anchors(run), "human-0", "accepted", "failed")

    with pytest.raises(ValueError, match="gate run of 'human-0' has no earlier review"):
        load_proposals(run, _anchors(run))


def test_duplicate_gate_run_is_rejected(run: Path) -> None:
    record_draft(run, _anchors(run), _draft("human", 0))
    record_review(run, _anchors(run), "human-0", "accepted", "failed")
    record_gate_run(run, _anchors(run), _gate_run("human", 0, "failed"))
    _forge(run, {"kind": "gate_run", "gate_run": asdict(_gate_run("human", 0, "failed"))})

    with pytest.raises(ValueError, match="repeats a draft, review or gate run"):
        load_proposals(run, _anchors(run))


def test_unknown_entry_kind_is_rejected(run: Path) -> None:
    record_draft(run, _anchors(run), _draft("human", 0))
    _forge(run, {"kind": "note", "proposal_id": "human-0"})

    with pytest.raises(ValueError, match="entry 1 has unknown kind 'note'"):
        load_proposals(run, _anchors(run))


def test_an_old_format_ledger_fails_with_a_schema_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = tmp_path / "study"
    with monkeypatch.context() as old:
        old.setattr(proposer_ledger, "SCHEMA", "proposer-study-v1")
        declare_proposer_study(run, DECLARATION)
        _fill(run, {"model": 0, "human": 0, "random": 0})
        _score(run)

    for read in (
        lambda run: load_gate_runs(run, _anchors(run)),
        lambda run: load_proposals(run, _anchors(run)),
        lambda run: record_draft(run, _anchors(run), _draft("human", 99)),
        lambda run: record_review(run, _anchors(run), "human-0", "accepted", "failed"),
        lambda run: record_gate_run(run, _anchors(run), _gate_run("human", 0, "failed")),
    ):
        with pytest.raises(
            ValueError, match="uses schema 'proposer-study-v1', but this version reads 'proposer-study-v2'"
        ):
            read(run)


@pytest.mark.parametrize(
    "entry",
    [
        {"kind": "gate_run"},
        {"kind": "gate_run", "gate_run": "human-0"},
        {"kind": "gate_run", "gate_run": {**asdict(_gate_run("human", 0, "failed")), "note": "extra"}},
        {
            "kind": "gate_run",
            "gate_run": {k: v for k, v in asdict(_gate_run("human", 0, "failed")).items() if k != "arm"},
        },
    ],
)
def test_a_malformed_gate_run_entry_is_rejected(run: Path, entry: dict[str, object]) -> None:
    record_draft(run, _anchors(run), _draft("human", 0))
    record_review(run, _anchors(run), "human-0", "accepted", "failed")
    _forge(run, entry)

    with pytest.raises(ValueError, match="entry 2 has a malformed gate run"):
        load_gate_runs(run, _anchors(run))


def test_a_gate_run_is_not_appended_to_a_ledger_that_fails_to_load(run: Path) -> None:
    record_draft(run, _anchors(run), _draft("human", 0))
    record_review(run, _anchors(run), "human-0", "accepted", "failed")
    _forge(run, _review("human-99"))
    entries = sorted((run / "trials").iterdir())

    with pytest.raises(ValueError, match="'human-99' has no earlier draft"):
        load_gate_runs(run, _anchors(run))
    with pytest.raises(ValueError, match="'human-99' has no earlier draft"):
        record_gate_run(run, _anchors(run), _gate_run("human", 0, "failed"))
    assert sorted((run / "trials").iterdir()) == entries
