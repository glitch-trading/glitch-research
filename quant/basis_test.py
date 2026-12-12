from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path


def _run(tmp_path: Path, *, unknown: bool = False) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "basis.json"
    declaration = {
        "asset": "BTC",
        "provenance": "synthetic",
        "split_day": 10,
        "end_day": 13,
        "configs": [{"training_days": 1, "quantile": "0.75"}, {"training_days": 1, "quantile": "1"}],
    }
    if unknown:
        declaration["unexpected"] = True
    rows = (
        (8, 0, "90"),
        (9, 0, "1"),
        (9, 1, "-2"),
        (9, 2, "3"),
        (9, 3, "4"),
        (10, 0, "-3"),
        (10, 1, "4"),
        (12, 0, "1"),
        (13, 0, "100"),
    )
    snapshots = [
        {
            "time_ms": (day * 24 + hour) * 3_600_000,
            "mark_price": str(Decimal(100) + Decimal(gap)),
            "oracle_price": "100",
        }
        for day, hour, gap in rows
    ]
    path.write_text(json.dumps({"declaration": declaration, "snapshots": snapshots}))
    return subprocess.run([sys.executable, "-m", "quant.basis", str(path)], capture_output=True, text=True, check=False)


def test_declared_allowances_and_day_coverage(tmp_path: Path) -> None:
    result = _run(tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["float_values"] == []
    assert report["missing_held_out_days"] == 1
    assert report["reference_is_internal_proxy"] is True
    assert report["reference_is_settlement_source"] is False
    first, second = report["trials"]
    assert first["basis_uncertainty"] == "3"
    assert first["training"] == {"covered": 3, "observations": 4}
    assert [row["coverage"] for row in first["held_out_days"]] == [
        {"covered": 1, "observations": 2},
        {"covered": 1, "observations": 1},
    ]
    assert first["held_out"] == {"covered": 2, "observations": 3}
    assert second["basis_uncertainty"] == "4"
    assert second["held_out"] == {"covered": 3, "observations": 3}


def test_rejects_an_undeclared_field(tmp_path: Path) -> None:
    result = _run(tmp_path, unknown=True)
    assert result.returncode == 2
    assert result.stdout == ""


def test_records_failed_trials() -> None:
    from quant.basis import DAY_MS, Config, Declaration, Snapshot, evaluate

    configs = (Config(1, Decimal("0.95")), Config(2, Decimal("0.95")))
    report = evaluate(
        (Snapshot(DAY_MS, Decimal("100.01"), Decimal(100)),),
        Declaration("ETH", "exploratory", 3, 4, configs),
    )
    missing_training, missing_test = report.trials
    assert missing_training.failure == "no_training_observations"
    assert missing_training.basis_uncertainty is None
    assert missing_test.failure == "no_held_out_observations"
    assert missing_test.basis_uncertainty == Decimal("0.01")
