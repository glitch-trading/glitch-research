from dataclasses import replace
from decimal import Decimal as D

import pytest

from quant.latency_cost import Cell, Declaration, Tick, evaluate


def declaration() -> Declaration:
    return Declaration(
        asset="BTC",
        provenance="synthetic",
        evaluation_start_ms=0,
        max_endpoint_age_ms=0,
        high_sigma_threshold=D("1"),
        cells=tuple(Cell(ms, "high", "sell", D("0"), 120_000, 60_000, D(".01")) for ms in (50, 250, 1000)),
    )


def test_rejects_nonchronological_ticks() -> None:
    with pytest.raises(ValueError):
        evaluate((Tick(50, D(101), D(1)), Tick(0, D(100), D(1))), declaration())


def test_accounts_for_direction_spread_and_effective_horizon() -> None:
    study = declaration()
    sell = study.cells[0]
    buy = replace(sell, side="buy")
    report = evaluate((Tick(0, D(100), D(1)), Tick(50, D(101), D(1))), replace(study, cells=(sell, buy)))
    assert report.underlying == "Hyperliquid (proxy)"
    first, second = report.trials
    assert first.observations == 1
    assert first.mean_cost == pytest.approx(D(".0346031029038193"), abs=D("1e-16"))
    assert second.mean_cost == 0


def test_monotone_on_monotone_simulated_path() -> None:
    ticks = tuple(Tick(ms, D(price), D(1)) for ms, price in ((0, 100), (50, 101), (250, 102), (1000, 103)))
    report = evaluate(ticks, declaration())
    first, second, third = (trial.mean_cost for trial in report.trials)
    assert first is not None and second is not None and third is not None
    assert 0 < first < second < third


def test_zero_sigma_and_missing_endpoints_are_distinct() -> None:
    study = declaration()
    calm = tuple(replace(cell, regime="low") for cell in study.cells)
    report = evaluate((Tick(0, D(100), D(0)), Tick(50, D(100), D(0))), replace(study, cells=calm))
    assert [(trial.mean_cost, trial.failure) for trial in report.trials] == [
        (D(0), None),
        (None, "no_eligible_endpoints"),
        (None, "no_eligible_endpoints"),
    ]


def test_rejects_unknown_declaration_key() -> None:
    with pytest.raises(TypeError):
        replace(declaration(), unexpected=True)  # type: ignore[call-arg]


def test_endpoint_uses_last_mid_before_target_and_respects_age() -> None:
    study = replace(declaration(), cells=declaration().cells[:1])
    ticks = (Tick(0, D(100), D(1)), Tick(49, D(101), D(0)), Tick(51, D(90), D(0)))
    strict = evaluate(ticks, study).trials[0]
    tolerant = evaluate(ticks, replace(study, max_endpoint_age_ms=1)).trials[0]
    assert strict.mean_cost is None
    assert tolerant.mean_cost == pytest.approx(D(".0346031029038193"), abs=D("1e-16"))


def test_spread_is_deducted_before_averaging() -> None:
    study = replace(declaration(), cells=declaration().cells[:1])
    ticks = (Tick(0, D(100), D(1)), Tick(50, D(101), D(1)), Tick(100, D(100), D(1)))
    (trial,) = evaluate(ticks, study).trials
    assert trial.observations == 2
    assert trial.mean_cost == pytest.approx(D(".01730155145190965"), abs=D("1e-16"))


@pytest.mark.parametrize("changes", [{"latency_ms": 0}, {"expiry_ms": 59_999}, {"half_spread": D("NaN")}])
def test_rejects_invalid_cell(changes: dict[str, int | D]) -> None:
    with pytest.raises(ValueError):
        replace(declaration().cells[0], **changes)  # type: ignore[arg-type]


def test_rejects_duplicate_declared_cells() -> None:
    study = declaration()
    with pytest.raises(ValueError):
        replace(study, cells=(study.cells[0], study.cells[0]))
