from __future__ import annotations

import pytest

from quant.funding_clock import FUNDING_CLOCK_TRIALS, funding_clock


@pytest.mark.parametrize("cutoff_ms", [0, -1, True])
def test_rejects_invalid_decision_cutoffs(cutoff_ms: int) -> None:
    with pytest.raises(ValueError):
        funding_clock(cutoff_ms)


@pytest.mark.parametrize(
    ("cutoff_ms", "expected"),
    [
        (3_299_999, (0, 0, 0, 0)),
        (3_300_000, (1, -1, 0, 0)),
        (3_599_999, (1, -1, 0, 0)),
        (3_600_000, (0, 0, 1, -1)),
        (3_899_999, (0, 0, 1, -1)),
        (3_900_000, (0, 0, 0, 0)),
        (86_400_000, (0, 0, 1, -1)),
    ],
)
def test_signed_clock_features_at_hourly_boundaries(cutoff_ms: int, expected: tuple[int, ...]) -> None:
    report = funding_clock(cutoff_ms)
    assert (report.cutoff_ms, report.float_statistics, report.values) == (cutoff_ms, (), expected)


def test_reports_each_declared_variant_once() -> None:
    assert {(trial.phase, trial.sign) for trial in FUNDING_CLOCK_TRIALS} == {
        ("pre", 1),
        ("pre", -1),
        ("post", 1),
        ("post", -1),
    }
    assert len({trial.trial_id for trial in FUNDING_CLOCK_TRIALS}) == 4
    assert funding_clock(3_600_000).trials == FUNDING_CLOCK_TRIALS
