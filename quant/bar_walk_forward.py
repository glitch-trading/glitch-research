from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise

from quant.bar_logistic import BarLogisticDeclaration, BarLogisticReport, SettledForecast, score_bar_drift


@dataclass(frozen=True)
class BarWalkForwardDeclaration:
    model: BarLogisticDeclaration
    first_target_cutoff_ms: int

    def __post_init__(self) -> None:
        if type(self.first_target_cutoff_ms) is not int or self.first_target_cutoff_ms <= 0:
            raise ValueError("expected a positive integer first target cutoff")


@dataclass(frozen=True)
class LabelInterval:
    settled: SettledForecast
    label_start_ms: int

    def __post_init__(self) -> None:
        if type(self.label_start_ms) is not int or not 0 < self.label_start_ms < self.settled.label_available_ms:
            raise ValueError("expected a positive integer label start before label availability")

    @property
    def cutoff_ms(self) -> int:
        return self.settled.forecast.config.cutoff_ms


@dataclass(frozen=True)
class WalkForwardFold:
    label_start_ms: int
    label_available_ms: int
    outcome: int
    training_cutoffs_ms: tuple[int, ...]
    purged_cutoffs_ms: tuple[int, ...]
    report: BarLogisticReport
    brier_deltas: tuple[Fraction | None, ...]


@dataclass(frozen=True)
class BarWalkForwardReport:
    declaration: BarWalkForwardDeclaration
    folds: tuple[WalkForwardFold, ...]


def brier_delta(probability: Fraction, baseline: Fraction, outcome: int) -> Fraction:
    return (probability - outcome) ** 2 - (baseline - outcome) ** 2


def walk_forward_bar_drift(
    declaration: BarWalkForwardDeclaration, rows: tuple[LabelInterval, ...]
) -> BarWalkForwardReport:
    if not rows or rows[-1].cutoff_ms < declaration.first_target_cutoff_ms:
        raise ValueError("expected at least one target at or after the declared cutoff")
    if any(left.cutoff_ms >= right.cutoff_ms for left, right in pairwise(rows)):
        raise ValueError("expected strictly increasing decision cutoffs")
    if len({(row.settled.forecast.config.asset, row.settled.forecast.config.source) for row in rows}) != 1:
        raise ValueError("expected a common asset and source for the walk-forward run")

    folds = []
    for index, target in enumerate(rows):
        if target.cutoff_ms < declaration.first_target_cutoff_ms:
            continue
        training = []
        purged = []
        label_boundary = min(target.cutoff_ms, target.label_start_ms)
        for previous in rows[:index]:
            if previous.settled.label_available_ms < label_boundary:
                training.append(previous)
            else:
                purged.append(previous.cutoff_ms)

        forecast = target.settled.forecast
        outcome = target.settled.outcome
        report = score_bar_drift(declaration.model, tuple(row.settled for row in training), forecast)
        baseline = Fraction(forecast.baseline)
        folds.append(
            WalkForwardFold(
                target.label_start_ms,
                target.settled.label_available_ms,
                outcome,
                tuple(row.cutoff_ms for row in training),
                tuple(purged),
                report,
                tuple(
                    None if score.probability is None else brier_delta(Fraction(score.probability), baseline, outcome)
                    for score in report.trials
                ),
            )
        )
    return BarWalkForwardReport(declaration, tuple(folds))
