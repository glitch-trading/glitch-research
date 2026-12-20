from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import groupby, pairwise
from random import Random
from typing import ClassVar

from quant.bar_drift import BAR_DRIFT_TRIALS, BarTrial
from quant.bar_logistic import Failure
from quant.bar_walk_forward import (
    BarWalkForwardDeclaration,
    BarWalkForwardReport,
    LabelInterval,
    WalkForwardFold,
    brier_delta,
    walk_forward_bar_drift,
)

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


def _lower_tail(observed: Fraction, nulls: Sequence[Fraction]) -> Fraction:
    return Fraction(1 + sum(null <= observed for null in nulls), 1 + len(nulls))


def _scores_by_order[T](
    outcomes: tuple[tuple[int, ...], ...],
    orders: tuple[tuple[int, ...], ...],
    observed: T,
    score: Callable[[Iterator[int]], T],
) -> tuple[T, ...]:
    scores = {tuple(range(len(outcomes))): observed}
    for order in orders:
        if order not in scores:
            scores[order] = score(outcome for day in order for outcome in outcomes[day])
    return tuple(scores[order] for order in orders)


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
        deltas.append((brier_delta(forecast, baseline, 0), brier_delta(forecast, baseline, 1)))
    if failures:
        return BarDayNullTrial(trial, tuple(failures), None, (), None)

    def mean_delta(outcomes: Iterator[int]) -> Fraction:
        return sum((delta[label] for delta, label in zip(deltas, outcomes, strict=True)), Fraction()) / len(folds)

    observed_delta = mean_delta(fold.outcome for fold in folds)
    null_deltas = _scores_by_order(labels, orders, observed_delta, mean_delta)
    return BarDayNullTrial(trial, (), observed_delta, null_deltas, _lower_tail(observed_delta, null_deltas))


def _day_blocks(folds: tuple[WalkForwardFold, ...]) -> tuple[tuple[int, tuple[WalkForwardFold, ...]], ...]:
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
    return days


def _draw_orders(declaration: BarDayNullDeclaration, count: int) -> tuple[tuple[int, ...], ...]:
    rng = Random(declaration.seed)
    order = list(range(count))
    draws = []
    for _ in range(declaration.draws):
        rng.shuffle(order)
        draws.append(tuple(order))
    return tuple(draws)


def bar_day_null(declaration: BarDayNullDeclaration, observed: BarWalkForwardReport) -> BarDayNullReport:
    folds = observed.folds
    days = _day_blocks(folds)
    if any(tuple(score.trial for score in fold.report.trials) != declaration.trials for fold in folds):
        raise ValueError("expected all declared signed trials in every fold")

    labels = tuple(tuple(fold.outcome for fold in block) for _, block in days)
    orders = _draw_orders(declaration, len(days))
    trials = tuple(_trial_null(trial, index, folds, labels, orders) for index, trial in enumerate(declaration.trials))
    return BarDayNullReport(declaration, observed, tuple(day * _DAY_MS for day, _ in days), orders, trials)


@dataclass(frozen=True)
class BarRefitScore:
    failures: tuple[tuple[int, Failure], ...]
    mean_delta: Fraction | None


@dataclass(frozen=True)
class BarRefitTrial:
    trial: BarTrial
    observed: BarRefitScore
    draws: tuple[BarRefitScore, ...]
    tail_fraction: Fraction | None


@dataclass(frozen=True)
class BarRefitNullReport:
    declaration: BarDayNullDeclaration
    observed: BarWalkForwardReport
    utc_day_starts_ms: tuple[int, ...]
    day_orders: tuple[tuple[int, ...], ...]
    trials: tuple[BarRefitTrial, ...]
    interpretation: str = field(
        init=False,
        default="Conditional diagnostic with fixed warm-up outcomes, predictors and supplied baselines. "
        "Only target-day outcomes are shuffled. Exchangeability has not been established.",
    )


def _refit_scores(report: BarWalkForwardReport) -> tuple[BarRefitScore, ...]:
    scores = []
    for index in range(len(BAR_DRIFT_TRIALS)):
        failures = []
        total = Fraction()
        for fold in report.folds:
            failure = fold.report.trials[index].failure
            delta = fold.brier_deltas[index]
            if failure is not None:
                failures.append((_cutoff(fold), failure))
            elif delta is None:
                raise ValueError("expected a Brier delta or a recorded scoring failure")
            else:
                total += delta
        scores.append(BarRefitScore(tuple(failures), None if failures else total / len(report.folds)))
    return tuple(scores)


def _refit_tail(observed: BarRefitScore, draws: tuple[BarRefitScore, ...]) -> Fraction | None:
    if observed.mean_delta is None:
        return None
    nulls = []
    for draw in draws:
        if draw.mean_delta is None:
            return None
        nulls.append(draw.mean_delta)
    return _lower_tail(observed.mean_delta, nulls)


def bar_refit_null(
    declaration: BarDayNullDeclaration, model: BarWalkForwardDeclaration, rows: tuple[LabelInterval, ...]
) -> BarRefitNullReport:
    observed = walk_forward_bar_drift(model, rows)
    days = _day_blocks(observed.folds)
    starts = tuple(day * _DAY_MS for day, _ in days)
    warmup_count = len(rows) - len(observed.folds)
    warmup, targets = rows[:warmup_count], rows[warmup_count:]
    if warmup and warmup[-1].cutoff_ms >= starts[0]:
        raise ValueError("expected warm-up decisions before the first target UTC day")
    outcomes = tuple(tuple(fold.outcome for fold in block) for _, block in days)

    orders = _draw_orders(declaration, len(days))
    observed_scores = _refit_scores(observed)

    def refit(labels: Iterator[int]) -> tuple[BarRefitScore, ...]:
        relabeled = tuple(
            replace(row, settled=replace(row.settled, outcome=label))
            for row, label in zip(targets, labels, strict=True)
        )
        return _refit_scores(walk_forward_bar_drift(model, (*warmup, *relabeled)))

    scores_by_draw = _scores_by_order(outcomes, orders, observed_scores, refit)
    trials = []
    for index, trial in enumerate(declaration.trials):
        draws = tuple(scores[index] for scores in scores_by_draw)
        score = observed_scores[index]
        trials.append(BarRefitTrial(trial, score, draws, _refit_tail(score, draws)))
    return BarRefitNullReport(declaration, observed, starts, orders, tuple(trials))
