from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from math import log
from statistics import mean

import pytest

from quant.pooling import Extremizing, PoolingDeclaration, PoolingObservation, evaluate


def declaration(*, override: bool = False) -> PoolingDeclaration:
    return PoolingDeclaration(("first", "second"), "synthetic", 100, Extremizing(0.8, 0.1, override))


def row(time: int, first: float, second: float, outcome: int) -> PoolingObservation:
    return PoolingObservation((("first", first), ("second", second)), outcome, time, time + 1, "synthetic")


def varied_fit() -> tuple[PoolingObservation, ...]:
    return (row(0, 0.2, 0.3, 0), row(2, 0.2, 0.6, 0), row(4, 0.8, 0.3, 1), row(6, 0.8, 0.6, 1))


@pytest.mark.parametrize("second", [(0.2, 0.8), (0.8, 0.2)])
def test_correlated_inputs_record_rejection_without_dropping_baseline(second: tuple[float, float]) -> None:
    fit = (row(0, 0.2, second[0], 0), row(2, 0.8, second[1], 1))
    result = evaluate(declaration(), fit, (row(100, 0.6, 0.9, 1),))
    assert [(trial.method, trial.failure) for trial in result.trials] == [
        ("equal_weight_logit", None),
        ("extremizing", "correlation_exceeds_bound"),
    ]


def test_declared_override_is_accounted_for() -> None:
    fit = (row(0, 0.2, 0.2, 0), row(2, 0.8, 0.8, 1))
    config = declaration(override=True)
    result = evaluate(config, fit, (row(100, 0.6, 0.9, 1),))
    assert result.declaration == config
    assert result.trials[1].max_abs_correlation == pytest.approx(1.0)
    assert result.trials[1].failure is None


def test_constant_input_cannot_establish_dependence_even_with_override() -> None:
    fit = (row(0, 0.2, 0.4, 0), row(2, 0.8, 0.4, 1))
    result = evaluate(declaration(override=True), fit, (row(100, 0.6, 0.9, 1),))
    assert result.trials[1].failure == "correlation_undefined"


def test_baseline_geometric_odds_and_scores_are_reported() -> None:
    result = evaluate(declaration(), varied_fit(), (row(100, 0.6, 0.9, 1),))
    baseline = result.trials[0]
    expected = 13.5**0.5 / (1 + 13.5**0.5)
    assert baseline.predictions == pytest.approx((expected,))
    assert baseline.multiplier is None
    assert baseline.scores is not None
    assert baseline.scores.brier == pytest.approx((1 - expected) ** 2)
    assert baseline.scores.log_loss == pytest.approx(-log(expected))
    assert tuple(name for name, _ in result.component_scores) == ("first", "second")


def test_extremizing_fits_only_earlier_labels() -> None:
    later = row(100, 0.6, 0.9, 1)
    original = evaluate(declaration(), varied_fit(), (later,)).trials[1]
    flipped = evaluate(declaration(), varied_fit(), (replace(later, outcome=0),)).trials[1]
    assert original.multiplier is not None and original.multiplier > 1
    assert original.multiplier == flipped.multiplier
    assert original.predictions == flipped.predictions
    assert original.scores != flipped.scores


def test_block_overlap_records_each_declared_trial() -> None:
    fit = (row(99, 0.2, 0.3, 0),)
    result = evaluate(declaration(), fit, (row(100, 0.6, 0.9, 1),))
    assert [trial.failure for trial in result.trials] == ["overlapping_blocks", "overlapping_blocks"]


@pytest.mark.parametrize(
    ("modify", "failure"),
    [
        (lambda value: replace(value, forecasts=value.forecasts[::-1]), "input_mismatch"),
        (lambda value: replace(value, label_source="hyperliquid_proxy"), "label_source_mismatch"),
    ],
)
def test_mismatched_rows_are_accounted_for(
    modify: Callable[[PoolingObservation], PoolingObservation], failure: str
) -> None:
    result = evaluate(declaration(), varied_fit(), (modify(row(100, 0.6, 0.9, 1)),))
    assert [trial.failure for trial in result.trials] == [failure, failure]


def test_empty_fit_keeps_the_parameter_free_baseline() -> None:
    result = evaluate(declaration(), (), (row(100, 0.6, 0.9, 1),))
    assert result.trials[0].failure is None
    assert result.trials[1].failure == "correlation_undefined"


def test_linear_pool_of_calibrated_forecasts_is_miscalibrated() -> None:
    outcomes: tuple[tuple[int, int, int, int], ...] = ((0, 0, 0, 0), (0, 1, 0, 1), (0, 1, 0, 1), (1, 1, 1, 1))
    buckets: tuple[dict[float, list[int]], ...] = tuple(defaultdict(list) for _ in range(3))
    for (first, second), labels in zip(((0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75)), outcomes, strict=True):
        for bucket, probability in zip(buckets, (first, second, (first + second) / 2), strict=True):
            bucket[probability].extend(labels)
    reliability = [{p: mean(labels) for p, labels in bucket.items()} for bucket in buckets]
    assert reliability == [
        {0.25: 0.25, 0.75: 0.75},
        {0.25: 0.25, 0.75: 0.75},
        {0.25: 0, 0.5: 0.5, 0.75: 1},
    ]


def test_baseline_only_records_one_trial_and_exploratory_evidence() -> None:
    config = replace(declaration(), extremizing=None)
    result = evaluate(config, (), (row(100, 0.6, 0.9, 1),))
    assert [(trial.method, trial.failure) for trial in result.trials] == [("equal_weight_logit", None)]
    assert result.evidence == "exploratory"


def test_empty_holdout_records_each_declared_trial() -> None:
    result = evaluate(declaration(), varied_fit(), ())
    assert [trial.failure for trial in result.trials] == ["empty_holdout", "empty_holdout"]


@pytest.mark.parametrize("probability", [0.0, 1.0, float("nan")])
def test_forecast_requires_open_unit_interval(probability: float) -> None:
    with pytest.raises(ValueError):
        row(100, 0.6, probability, 1)


def test_declaration_rejects_unknown_field() -> None:
    with pytest.raises(TypeError):
        PoolingDeclaration(("first", "second"), "synthetic", 100, None, extra=True)  # type: ignore[call-arg]
