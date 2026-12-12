from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby, pairwise
from random import Random
from typing import ClassVar

from quant.bar_drift import BAR_DRIFT_TRIALS, BarTrial
from quant.bar_logistic import Failure
from quant.bar_walk_forward import BarWalkForwardReport, WalkForwardFold

_DAY_MS = 86_400_000


@dataclass(frozen=True)
class BarDayNullDeclaration:
    seed: int
    draws: int
    block_ms: ClassVar[int] = _DAY_MS
    trials: ClassVar[tuple[BarTrial, ...]] = BAR_DRIFT_TRIALS

    def __post_init__(self) -> None:
        if type(self.seed) is not int:
            raise ValueError("expected an integer seed")
        if type(self.draws) is not int or self.draws < 1000:
            raise ValueError("expected at least 1000 permutation draws")


@dataclass(frozen=True)
class BarDayNullTrial:
    trial: BarTrial
    failures: tuple[tuple[int, Failure], ...]
    observed_delta: Fraction | None
    null_deltas: tuple[Fraction, ...]
    tail_fraction: Fraction | None


@dataclass(frozen=True)
class BarDayNullReport:
    declaration: BarDayNullDeclaration
    observed: BarWalkForwardReport
    utc_day_starts_ms: tuple[int, ...]
    day_orders: tuple[tuple[int, ...], ...]
    trials: tuple[BarDayNullTrial, ...]


def _cutoff(fold: WalkForwardFold) -> int:
    return fold.report.target.cutoff_ms


def _trial_null(
    trial: BarTrial,
    index: int,
    folds: tuple[WalkForwardFold, ...],
    labels: tuple[tuple[int, ...], ...],
    orders: tuple[tuple[int, ...], ...],
) -> BarDayNullTrial:
    failures = []
    deltas = []
    for fold in folds:
        score = fold.report.trials[index]
        if score.failure is not None:
            failures.append((_cutoff(fold), score.failure))
            continue
        if score.probability is None:
            raise ValueError("expected a probability or a recorded scoring failure")
        forecast, baseline = Fraction(score.probability), Fraction(fold.report.baseline)
        deltas.append((forecast**2 - baseline**2, (forecast - 1) ** 2 - (baseline - 1) ** 2))
    if failures:
        return BarDayNullTrial(trial, tuple(failures), None, (), None)

    def mean_delta(order: tuple[int, ...]) -> Fraction:
        outcomes = (outcome for day in order for outcome in labels[day])
        return sum((delta[label] for delta, label in zip(deltas, outcomes, strict=True)), Fraction()) / len(folds)

    observed_delta = mean_delta(tuple(range(len(labels))))
    null_deltas = tuple(mean_delta(order) for order in orders)
    tail = Fraction(1 + sum(delta <= observed_delta for delta in null_deltas), 1 + len(orders))
    return BarDayNullTrial(trial, (), observed_delta, null_deltas, tail)


def bar_day_null(declaration: BarDayNullDeclaration, observed: BarWalkForwardReport) -> BarDayNullReport:
    folds = observed.folds
    if any(_cutoff(left) >= _cutoff(right) for left, right in pairwise(folds)):
        raise ValueError("expected increasing forecast cutoffs")
    days = tuple((day, tuple(block)) for day, block in groupby(folds, key=lambda fold: _cutoff(fold) // _DAY_MS))
    if len(days) < 2:
        raise ValueError("expected at least two UTC forecast days")
    slots = tuple(_cutoff(fold) % _DAY_MS for fold in days[0][1])
    for day, block in days:
        if tuple(_cutoff(fold) % _DAY_MS for fold in block) != slots:
            raise ValueError("expected matching UTC decision slots in every day block")
        if any(
            not day * _DAY_MS <= fold.label_start_ms < fold.label_available_ms < (day + 1) * _DAY_MS for fold in block
        ):
            raise ValueError("expected labels wholly within their UTC decision day")
    if any(tuple(score.trial for score in fold.report.trials) != declaration.trials for fold in folds):
        raise ValueError("expected all declared signed trials in every fold")

    labels = tuple(tuple(fold.outcome for fold in block) for _, block in days)
    rng = Random(declaration.seed)
    order = list(range(len(days)))
    draws = []
    for _ in range(declaration.draws):
        rng.shuffle(order)
        draws.append(tuple(order))
    orders = tuple(draws)
    trials = tuple(_trial_null(trial, index, folds, labels, orders) for index, trial in enumerate(declaration.trials))
    return BarDayNullReport(declaration, observed, tuple(day * _DAY_MS for day, _ in days), orders, trials)
