from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

DECLARATION = Path("studies/hip3-xyz100-fees-forward-001/declaration.json")


@pytest.fixture
def capture(tmp_path: Path) -> tuple[Path, dict[str, object], bytes]:
    artifact = b'{"value":"sample"}\n'
    (tmp_path / "saved.json").write_bytes(artifact)
    cutoff = json.loads(DECLARATION.read_text())["collect_from_ms"]
    return (
        tmp_path / "capture.json",
        {
            "market": "xyz:XYZ100",
            "growth_mode": {"observed_at_ms": cutoff, "source": "fixture", "artifact": "saved.json"},
            "deployer_fee": None,
            "protocol_fee": None,
        },
        artifact,
    )


def _run(path: Path, payload: dict[str, object]) -> subprocess.CompletedProcess[str]:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "quant.hip3_fee_capture", str(DECLARATION), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_partial_capture_reports_missing_sources_and_hash(
    capture: tuple[Path, dict[str, object], bytes],
) -> None:
    path, payload, artifact = capture
    result = _run(path, payload)
    assert result.returncode == 1
    report = json.loads(result.stdout)
    assert report["missing"] == ["deployer_fee", "protocol_fee"]
    assert report["observations"]["growth_mode"]["sha256"] == hashlib.sha256(artifact).hexdigest()
    assert report["coverage"] == "point_observations_only"


def test_complete_capture_still_requires_source_review(capture: tuple[Path, dict[str, object], bytes]) -> None:
    path, payload, _ = capture
    result = _run(path, {**payload, "deployer_fee": payload["growth_mode"], "protocol_fee": payload["growth_mode"]})
    assert result.returncode == 0
    assert json.loads(result.stdout)["source_review"] == "required"


@pytest.mark.parametrize("invalid", ["before_cutoff", "wrong_market", "missing_file", "empty_file"])
def test_rejects_invalid_capture(capture: tuple[Path, dict[str, object], bytes], invalid: str) -> None:
    path, payload, _ = capture
    record = payload["growth_mode"]
    assert isinstance(record, dict)
    match invalid:
        case "before_cutoff":
            record["observed_at_ms"] -= 1
        case "wrong_market":
            payload["market"] = "rwa:OTHER"
        case "missing_file":
            record["artifact"] = "missing.json"
        case "empty_file":
            (path.parent / "saved.json").write_bytes(b"")
    result = _run(path, payload)
    assert result.returncode == 2
    assert not result.stdout
