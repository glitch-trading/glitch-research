from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from quant.bar_day_null import BarDayNullDeclaration
from quant.bar_drift import BAR_DRIFT_TRIALS
from quant.bar_refit_null_test import fixture
from quant.bar_trial_ledger import record_bar_refit_null

_NULL = BarDayNullDeclaration(seed=7, draws=1000)


def test_refit_rejection_retains_registration_and_cannot_be_overwritten(tmp_path: Path) -> None:
    model, rows = fixture()
    run = tmp_path / "attempt"

    with pytest.raises(ValueError):
        record_bar_refit_null(run, _NULL, model, rows[:4])

    before = {path.name: path.read_bytes() for path in run.iterdir()}
    registration = json.loads(before["declaration.json"])
    assert [trial["trial_id"] for trial in registration["trials"]] == [t.trial_id for t in BAR_DRIFT_TRIALS]
    assert json.loads(before["result.json"]) == {"status": "failed", "code": "invalid_input"}
    with pytest.raises(FileExistsError):
        record_bar_refit_null(run, _NULL, model, rows)
    assert {path.name: path.read_bytes() for path in run.iterdir()} == before


@pytest.mark.parametrize("missing_class", [False, True])
def test_refit_ledger_accounts_for_all_signed_trials_and_draws(tmp_path: Path, missing_class: bool) -> None:
    model, rows = fixture()
    run = tmp_path / "attempt"
    report = record_bar_refit_null(run, _NULL, model, rows[1:] if missing_class else rows)

    registration = json.loads((run / "declaration.json").read_bytes())
    assert registration["schema"] == "bar-refit-null-v1"
    assert registration["null"] == {"seed": 7, "draws": 1000, "block_ms": 86_400_000}
    assert registration["declaration"]["model"]["ridge"] == "0.25"
    result = json.loads((run / "result.json").read_bytes())
    assert result["status"] == "completed"
    stored = result["report"]
    assert tuple(map(tuple, stored["day_orders"])) == report.day_orders
    assert [trial["trial"]["trial_id"] for trial in stored["trials"]] == [t.trial_id for t in BAR_DRIFT_TRIALS]
    for trial, expected in zip(stored["trials"], report.trials, strict=True):
        assert len(trial["draws"]) == _NULL.draws
        if missing_class:
            assert trial["tail_fraction"] is None
            assert all(draw["failures"][0] == [rows[2].cutoff_ms, "missing_outcome_class"] for draw in trial["draws"])
        else:
            assert isinstance(trial["tail_fraction"], str)
            assert Fraction(trial["tail_fraction"]) == expected.tail_fraction
            assert all(isinstance(draw["mean_delta"], str) for draw in trial["draws"])
            assert [Fraction(draw["mean_delta"]) for draw in trial["draws"]] == [
                draw.mean_delta for draw in expected.draws
            ]
