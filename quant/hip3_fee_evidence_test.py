from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


def _run(manifest: Path, evidence: dict[str, object], assumptions: dict[str, str]) -> subprocess.CompletedProcess[str]:
    manifest.write_text(
        json.dumps(
            {
                "market": "rwa:INDEX",
                "window": {"start_ms": 10, "end_ms": 40},
                "assumptions": assumptions,
                "evidence": evidence,
            }
        ),
        encoding="utf-8",
    )
    return subprocess.run(
        [sys.executable, "-m", "quant.hip3_fee_evidence", str(manifest)], capture_output=True, text=True, check=False
    )


ASSUMPTIONS = {"tier": "base tier", "referral": "none", "builder": "none"}
FULL = {"start_ms": 5, "end_ms": 45, "source": "archive record 1"}


def test_reports_gaps_separately_and_requires_source_review(tmp_path: Path) -> None:
    result = _run(
        tmp_path / "manifest.json",
        {
            "growth_mode": [],
            "deployer_fee": [{"start_ms": 15, "end_ms": 25, "source": "archive record 2"}],
            "protocol_fee": [FULL],
        },
        ASSUMPTIONS,
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["gaps"] == {
        "growth_mode": [{"start_ms": 10, "end_ms": 40}],
        "deployer_fee": [{"start_ms": 10, "end_ms": 15}, {"start_ms": 25, "end_ms": 40}],
        "protocol_fee": [],
    }


def test_contiguous_records_cover_window_but_require_source_review(tmp_path: Path) -> None:
    growth = [
        {"start_ms": 20, "end_ms": 40, "source": "archive record 3"},
        {"start_ms": 10, "end_ms": 20, "source": "archive record 2"},
    ]
    result = _run(
        tmp_path / "manifest.json", {"growth_mode": growth, "deployer_fee": [FULL], "protocol_fee": [FULL]}, ASSUMPTIONS
    )
    assert result.returncode == 0
    assert json.loads(result.stdout)["status"] == "supplied_intervals_cover_window"
    assert json.loads(result.stdout)["source_review"] == "required"


@pytest.mark.parametrize(
    ("growth", "assumptions"),
    [
        ([{"growthMode": "enabled"}], ASSUMPTIONS),
        ([FULL, FULL], ASSUMPTIONS),
        ([{**FULL, "end_ms": 5}], ASSUMPTIONS),
        ([{**FULL, "source": " "}], ASSUMPTIONS),
        ([FULL], {**ASSUMPTIONS, "tier": ""}),
    ],
)
def test_rejects_ambiguous_evidence(tmp_path: Path, growth: list[object], assumptions: dict[str, str]) -> None:
    result = _run(
        tmp_path / "manifest.json", {"growth_mode": growth, "deployer_fee": [FULL], "protocol_fee": [FULL]}, assumptions
    )
    assert result.returncode == 2
    assert not result.stdout
