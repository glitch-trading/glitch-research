from __future__ import annotations

from dataclasses import replace
from math import inf, nan

import pytest

from quant.calibration import CalibrationDeclaration, Method, Observation, evaluate


def rows(start: int, probabilities: tuple[float, ...]) -> tuple[Observation, ...]:
    return tuple(
        Observation(
            probability, int(index % 10 < (2 if index < 100 else 8)), start + index, start + index + 1, "synthetic"
        )
        for index, probability in enumerate(probabilities)
    )


@pytest.mark.parametrize("probability", [0.0, 1.0, nan, inf, -0.1])
def test_rejects_invalid_probabilities(probability: float) -> None:
    with pytest.raises(ValueError):
        Observation(probability, 1, 0, 1, "synthetic")


def test_refuses_labels_remaining_open_at_test_start() -> None:
    earlier = rows(0, (0.4,) * 100 + (0.6,) * 100)
    later = rows(200, (0.4,) * 100 + (0.6,) * 100)
    result = evaluate(CalibrationDeclaration("platt", "synthetic", 200), earlier, later)
    assert result.failure == "overlapping_blocks"


@pytest.mark.parametrize("method", ["platt", "temperature", "beta", "isotonic"])
def test_test_outcomes_cannot_change_predictions(method: Method) -> None:
    declaration = CalibrationDeclaration(method, "synthetic", 300, 100 if method == "isotonic" else None)
    earlier = rows(0, (0.4,) * 100 + (0.6,) * 100)
    later = rows(300, (0.4,) * 100 + (0.6,) * 100)
    result = evaluate(declaration, earlier, later)
    adversarial = evaluate(declaration, earlier, tuple(replace(row, outcome=1 - row.outcome) for row in later))
    assert result.report is not None
    assert adversarial.report is not None
    assert result.report.predictions == adversarial.report.predictions
    assert result.report.calibrated != adversarial.report.calibrated


@pytest.mark.parametrize("method", ["platt", "temperature", "beta", "isotonic"])
def test_paired_score_improves_on_later_synthetic_block(method: Method) -> None:
    declaration = CalibrationDeclaration(method, "synthetic", 300, 100 if method == "isotonic" else None)
    earlier = rows(0, (0.4,) * 100 + (0.6,) * 100)
    later = rows(300, (0.4,) * 100 + (0.6,) * 100)
    result = evaluate(declaration, earlier, later)
    assert result.declaration_sha256 == declaration.sha256
    assert result.report is not None
    assert result.report.raw.brier == pytest.approx(0.20)
    assert result.report.calibrated.brier == pytest.approx(0.16, abs=1e-4)
    assert result.report.calibrated.log_loss < result.report.raw.log_loss
    assert 0 < result.report.predictions[0] < result.report.predictions[-1] < 1


@pytest.mark.parametrize("method", ["platt", "temperature", "beta", "isotonic"])
def test_preserves_calibrated_probabilities(method: Method) -> None:
    declaration = CalibrationDeclaration(method, "synthetic", 300, 100 if method == "isotonic" else None)
    probabilities = (0.2,) * 100 + (0.8,) * 100
    result = evaluate(declaration, rows(0, probabilities), rows(300, probabilities))
    assert result.report is not None
    assert result.report.predictions == pytest.approx(probabilities, abs=1e-6)


def test_isotonic_records_rejection_when_a_step_is_too_small() -> None:
    declaration = CalibrationDeclaration("isotonic", "synthetic", 300, 101)
    result = evaluate(declaration, rows(0, (0.4,) * 100 + (0.6,) * 100), rows(300, (0.5,)))
    assert result.failure == "insufficient_step_samples"
    assert result.declaration_sha256 == declaration.sha256
    assert result.report is None


def test_rejects_test_forecasts_before_declared_cutoff() -> None:
    declaration = CalibrationDeclaration("platt", "synthetic", 300)
    result = evaluate(declaration, rows(0, (0.4,)), rows(299, (0.6,)))
    assert result.failure == "overlapping_blocks"


def test_rejects_mismatched_label_provenance() -> None:
    declaration = CalibrationDeclaration("temperature", "hyperliquid_proxy", 300)
    result = evaluate(declaration, rows(0, (0.2,)), rows(300, (0.8,)))
    assert result.failure == "label_source_mismatch"


def test_isotonic_pools_violators_and_keeps_extremes_open() -> None:
    declaration = CalibrationDeclaration("isotonic", "synthetic", 300, 100)
    earlier = tuple(
        Observation(probability, outcome, 0, 1, "synthetic")
        for probability, outcome in ((0.1, 0), (0.3, 1), (0.5, 0), (0.8, 1))
        for _ in range(100)
    )
    result = evaluate(declaration, earlier, rows(300, (0.01, 0.3, 0.5, 0.99)))
    assert result.report is not None
    low, left, right, high = result.report.predictions
    assert 0 < low < left == right == 0.5 < high < 1


def test_platt_reports_intercept_at_half() -> None:
    declaration = CalibrationDeclaration("platt", "synthetic", 300)
    earlier = tuple(
        Observation(p, int(index < positives), 0, 1, "synthetic")
        for p, positives in ((0.2, 20), (0.5, 60), (0.8, 90))
        for index in range(100)
    )
    result = evaluate(declaration, earlier, rows(300, (0.5,)))
    assert result.report is not None
    assert result.report.logit_intercept_at_half is not None
    assert result.report.logit_slope_at_half is not None
    assert result.report.logit_intercept_at_half > 0
    assert result.report.logit_slope_at_half > 0


@pytest.mark.parametrize("probability, outcome", [(1e-10, 1), (1 - 1e-10, 0)])
def test_log_loss_clips_extreme_probabilities(probability: float, outcome: int) -> None:
    declaration = CalibrationDeclaration("isotonic", "synthetic", 300, 100)
    earlier = tuple(Observation(0.5, 1 - outcome, 0, 1, "synthetic") for _ in range(100))
    later = (Observation(probability, outcome, 300, 301, "synthetic"),)
    result = evaluate(declaration, earlier, later)
    assert result.report is not None
    assert result.report.raw.log_loss == pytest.approx(13.815510557964274)
    assert result.report.calibrated.log_loss == result.report.raw.log_loss
