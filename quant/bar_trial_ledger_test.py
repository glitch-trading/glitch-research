from __future__ import annotations

import json
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from quant.bar_drift import BAR_DRIFT_TRIALS
from quant.bar_logistic import BarLogisticDeclaration
from quant.bar_trial_ledger import record_bar_walk_forward
from quant.bar_walk_forward import BarWalkForwardDeclaration, LabelInterval
from quant.bar_walk_forward_test import observation


@pytest.fixture
def rows() -> tuple[LabelInterval, ...]:
    return (observation(1, True, 13, 16), observation(8, False, 20, 22), observation(18, True, 25, 32))


@pytest.fixture
def declaration(rows: tuple[LabelInterval, ...]) -> BarWalkForwardDeclaration:
    return BarWalkForwardDeclaration(BarLogisticDeclaration(Decimal("0.25")), rows[1].cutoff_ms)


def test_persists_every_signed_outcome_with_exact_scores(
    tmp_path: Path, declaration: BarWalkForwardDeclaration, rows: tuple[LabelInterval, ...]
) -> None:
    run = tmp_path / "attempt"
    report = record_bar_walk_forward(run, declaration, rows)

    registered = json.loads((run / "declaration.json").read_text())
    result = json.loads((run / "result.json").read_text())
    trial_ids = [trial.trial_id for trial in BAR_DRIFT_TRIALS]
    assert [trial["trial_id"] for trial in registered["trials"]] == trial_ids
    assert registered["declaration"]["model"]["ridge"] == "0.25"
    assert result["status"] == "completed"
    failed, scored = result["report"]["folds"]
    for fold in (failed, scored):
        assert [score["trial"]["trial_id"] for score in fold["report"]["trials"]] == trial_ids
        assert fold["report"]["evidence"] == "synthetic"
    assert [score["failure"] for score in failed["report"]["trials"]] == ["missing_outcome_class"] * len(trial_ids)
    assert failed["brier_deltas"] == [None] * len(trial_ids)
    assert [Fraction(delta) for delta in scored["brier_deltas"]] == list(report.folds[1].brier_deltas)
    for score, expected in zip(scored["report"]["trials"], report.folds[1].report.trials, strict=True):
        assert isinstance(score["probability"], str)
        assert Decimal(score["probability"]) == expected.probability


def test_rejected_run_retains_declaration_and_failure(
    tmp_path: Path, declaration: BarWalkForwardDeclaration, rows: tuple[LabelInterval, ...]
) -> None:
    run = tmp_path / "attempt"
    with pytest.raises(ValueError):
        record_bar_walk_forward(run, declaration, (*rows, rows[-1]))

    registered = json.loads((run / "declaration.json").read_text())
    assert len(registered["trials"]) == len(BAR_DRIFT_TRIALS)
    assert json.loads((run / "result.json").read_text()) == {"status": "failed", "code": "invalid_input"}


def test_rejects_reuse_without_overwriting(
    tmp_path: Path, declaration: BarWalkForwardDeclaration, rows: tuple[LabelInterval, ...]
) -> None:
    run = tmp_path / "attempt"
    record_bar_walk_forward(run, declaration, rows)
    before = {path.name: path.read_bytes() for path in run.iterdir()}

    with pytest.raises(FileExistsError):
        record_bar_walk_forward(run, declaration, ())
    assert {path.name: path.read_bytes() for path in run.iterdir()} == before


def test_input_digest_detects_changed_baseline(
    tmp_path: Path, declaration: BarWalkForwardDeclaration, rows: tuple[LabelInterval, ...]
) -> None:
    last = rows[-1]
    forecast = replace(last.settled.forecast, baseline=Decimal("0.47"))
    changed = (*rows[:-1], replace(last, settled=replace(last.settled, forecast=forecast)))
    paths = [tmp_path / name for name in ("first", "replay", "changed")]
    for run, inputs in zip(paths, (rows, rows, changed), strict=True):
        record_bar_walk_forward(run, declaration, inputs)

    first, replay, different = [json.loads((run / "declaration.json").read_text())["inputs_sha256"] for run in paths]
    assert first == replay
    assert first != different
