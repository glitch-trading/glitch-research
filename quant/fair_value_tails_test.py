from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from random import Random
from statistics import NormalDist

import pytest

from quant import fair_value_tails as tails


def row(origin: int, settlement: str = "101", strike: str = "100") -> tails.Observation:
    return tails.Observation(origin, origin + 300, Decimal("100"), Decimal(strike), Decimal(settlement), 0.0, 0.01)


def declaration(start: int = 1200) -> tails.Declaration:
    return tails.Declaration("BTC", "synthetic", 300, start, 2, 0)


def test_rejects_unknown_declaration_field(tmp_path: Path) -> None:
    payload = {
        "declaration": {
            "asset": "BTC",
            "price_role": "synthetic",
            "horizon_seconds": 300,
            "evaluation_start": 1200,
            "training_samples": 2,
            "embargo_seconds": 0,
            "typo": True,
        },
        "observations": [],
    }
    path = tmp_path / "input.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        tails.read_input(path)


def test_accounts_for_every_declared_trial_and_origin() -> None:
    rows = (row(0, "99"), row(600), row(1200, "100", "110"), row(1800, "100", "90"))
    report = tails.evaluate(declaration(600), rows)
    assert tuple((trial.method, trial.scored, trial.insufficient_history) for trial in report.trials) == (
        ("gaussian", 2, 1),
        ("empirical", 2, 1),
    )
    for trial in report.trials:
        assert (trial.lower.count, trial.lower.up_count, trial.upper.count, trial.upper.up_count) == (1, 0, 1, 1)


def test_purges_labels_through_forecast_origin() -> None:
    rows = (row(0, "99"), row(600), row(900, "1000"), row(1200), row(1800))
    changed = (*rows[:2], row(900, "1"), rows[3], row(1800, "1"))
    assert tails.evaluate(declaration(), rows).predictions[0] == tails.evaluate(declaration(), changed).predictions[0]


def test_empirical_survival_is_monotone_and_gaussian_under_gaussian_sampling() -> None:
    rng = Random(53)
    residuals = tuple(sorted(rng.gauss(0, 1) for _ in range(20_000)))
    thresholds = (-2.0, -1.5, 0.0, 1.5, 2.0)
    probabilities = tuple(tails.empirical_survival(residuals, threshold) for threshold in thresholds)
    assert probabilities == tuple(sorted(probabilities, reverse=True))
    assert probabilities == pytest.approx(tuple(NormalDist().cdf(-threshold) for threshold in thresholds), abs=0.01)


def test_equality_is_not_up() -> None:
    report = tails.evaluate(declaration(), (row(0), row(600), row(1200, "100")))
    assert report.predictions[0].up is False
    assert tails.empirical_survival((0.0, 0.0), 0.0) == 0.0
