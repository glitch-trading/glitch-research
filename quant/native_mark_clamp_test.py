from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def row(time_ms: int, asset: str, mark: str, fraction: str | None = "0.125") -> dict[str, object]:
    return {
        "time_ms": time_ms,
        "asset": asset,
        "dex": "",
        "oraclePx": "10",
        "markPx": mark,
        "fundingClamp": fraction,
        "priceDecimals": 1,
    }


def run(tmp_path: Path, rows: list[dict[str, object]]) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "archive.json"
    path.write_text(json.dumps({"start_ms": 2, "end_ms": 6, "rows": rows}), encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "quant.native_mark_clamp", str(path)], capture_output=True, text=True, check=False
    )


def test_rejects_duplicate_asset_timestamp(tmp_path: Path) -> None:
    result = run(tmp_path, [row(2, "A", "8.8"), row(2, "A", "11.2")])
    assert result.returncode == 2


def test_reports_per_asset_counts_and_compares_predictions_on_common_rows(tmp_path: Path) -> None:
    result = run(
        tmp_path,
        [
            row(1, "A", "12"),
            row(2, "A", "11.2"),
            row(3, "A", "8.8"),
            row(4, "A", "8.7", None),
            row(5, "A", "8.7"),
            row(2, "B", "10"),
        ],
    )
    assert result.returncode == 0, result.stderr
    assets = json.loads(result.stdout)["assets"]
    asset = assets["A"]
    assert (asset["rows"], asset["band_rows"], asset["contained"], asset["touches"]) == (4, 3, 2, 2)
    assert asset["comparison_rows"] == 3
    assert asset["predictions"] == {
        "clamped_previous_mark": {"absolute_error_sum": "2.5", "direction_hits": 1, "touches": 3, "touch_hits": 2},
        "oracle": {"absolute_error_sum": "3.7", "direction_hits": 2, "touches": 0, "touch_hits": 0},
        "previous_mark": {"absolute_error_sum": "3.2", "direction_hits": 1, "touches": 1, "touch_hits": 1},
    }
    assert assets["B"]["comparison_rows"] == 0


def test_saturates_downside_only_and_counts_unavailable_bands(tmp_path: Path) -> None:
    result = run(
        tmp_path,
        [
            row(2, "A", "1", "1.5"),
            row(3, "A", "25", "1.5"),
            row(4, "A", "10") | {"oraclePx": "0"},
            row(5, "A", "10", None),
        ],
    )
    assert result.returncode == 0, result.stderr
    counts = json.loads(result.stdout)["assets"]["A"]
    assert (counts["band_rows"], counts["touches"], counts["zero_oracle"], counts["missing_override"]) == (2, 2, 1, 1)


def test_rejects_percentage_string(tmp_path: Path) -> None:
    assert run(tmp_path, [row(2, "A", "10", "12.5%")]).returncode == 2


def test_checks_archive_bounds_per_asset_without_changing_score_eligibility(tmp_path: Path) -> None:
    result = run(
        tmp_path,
        [
            row(1, "A", "12"),
            row(2, "A", "11.2") | {"archivedBand": {"lower": "8.80", "upper": "11.20"}},
            row(3, "A", "8.8") | {"archivedBand": {"lower": "8.8", "upper": "11.3"}},
            row(4, "A", "10"),
            row(2, "B", "10"),
        ],
    )
    assert result.returncode == 0, result.stderr
    assets = json.loads(result.stdout)["assets"]
    assert assets["A"]["archive_band_check"] == {
        "checked_rows": 2,
        "matched_rows": 1,
        "lower_mismatches": 0,
        "upper_mismatches": 1,
    }
    assert assets["A"]["band_rows"] == assets["A"]["comparison_rows"] == 3
    assert assets["B"]["archive_band_check"]["checked_rows"] == 0


def test_rejects_partial_archived_band(tmp_path: Path) -> None:
    assert run(tmp_path, [row(2, "A", "10") | {"archivedBand": {"lower": "8.8"}}]).returncode == 2


def test_rejects_inverted_archived_band(tmp_path: Path) -> None:
    assert run(tmp_path, [row(2, "A", "10") | {"archivedBand": {"lower": "11.2", "upper": "8.8"}}]).returncode == 2


def test_rejects_archived_band_without_proxy_inputs(tmp_path: Path) -> None:
    observed = row(2, "A", "10", None) | {"archivedBand": {"lower": "8.8", "upper": "11.2"}}
    assert run(tmp_path, [observed]).returncode == 2
