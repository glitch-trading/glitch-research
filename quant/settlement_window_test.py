from __future__ import annotations

import json
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from subprocess import run
from sys import executable

import pytest

from quant.settlement_window import Config, Declaration, Tick, evaluate


def declaration() -> Declaration:
    return Declaration("BTC", "point", "synthetic", (Config(10_000, 10_001, Decimal(2), Decimal("0.02")),))


def recording() -> tuple[Tick, ...]:
    regular = tuple(
        Tick(
            time,
            Decimal(102 if time == 900_000 else 100),
            Decimal(10 if time == 900_000 else (time // 10_000) % 3 + 1),
            "sell" if time == 890_000 else "buy",
        )
        for time in range(0, 920_000, 10_000)
    )
    return (*regular[:90], Tick(895_000, Decimal(100), Decimal(3), "sell"), *regular[90:])


def test_rejects_unknown_config_field() -> None:
    with pytest.raises(TypeError):
        Config(**json.loads('{"unexpected": 1}'))


def test_rejects_out_of_order_ticks() -> None:
    with pytest.raises(ValueError):
        evaluate(tuple(reversed(recording())), declaration())


def test_accounts_for_signed_notional_and_boundary_membership() -> None:
    trial = evaluate(recording(), declaration()).trials[0]
    assert [(row.anchor_ms, row.kind) for row in trial.windows] == [
        (600_000, "5m_only"),
        (450_000, "5m_placebo"),
        (900_000, "15m_shared"),
        (750_000, "15m_placebo"),
    ]
    row = trial.windows[2]
    assert row.flow == Decimal(720)
    assert row.baseline_flows == (Decimal(200), Decimal(300), Decimal(100))
    assert row.pre_move == Decimal(2)
    assert row.post_move == Decimal(-2)
    assert row.settlement_pressure is True
    assert row.moneyness == "near"


def test_rejects_gap_and_retains_failed_window_in_trial() -> None:
    ticks = tuple(tick for tick in recording() if tick.time_ms != 880_000)
    row = evaluate(ticks, declaration()).trials[0].windows[2]
    assert row.failure == "gap"
    assert row.settlement_pressure is None


def test_ledger_keeps_empty_variant() -> None:
    trial = evaluate(recording()[:5], declaration()).trials[0]
    assert trial.failure == "no_candidate_blocks"
    assert trial.windows == ()


def test_cli_serializes_proxy_report(tmp_path: Path) -> None:
    source = tmp_path / "input.json"
    source.write_text(
        json.dumps({"declaration": asdict(declaration()), "ticks": [asdict(t) for t in recording()]}, default=str)
    )
    result = run([executable, "-m", "quant.settlement_window", str(source)], capture_output=True, check=True)
    report = json.loads(result.stdout)
    assert report["float_values"] == []
    assert report["trials"][0]["windows"][2]["flow"] == "720"


def test_buys_without_downward_reversal_do_not_flag() -> None:
    ticks = (*recording()[:-1], Tick(910_000, Decimal(103), Decimal(1), "buy"))
    assert evaluate(ticks, declaration()).trials[0].windows[2].settlement_pressure is False


def test_cli_rejects_extra_tick_fields(tmp_path: Path) -> None:
    source = tmp_path / "input.json"
    tick = {**asdict(recording()[0]), "extra": 1}
    source.write_text(json.dumps({"declaration": asdict(declaration()), "ticks": [tick]}, default=str))
    result = run([executable, "-m", "quant.settlement_window", str(source)], capture_output=True, check=False)
    assert result.returncode == 2
