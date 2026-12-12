from __future__ import annotations

from bisect import bisect_left, insort
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from fractions import Fraction
from math import ceil, isqrt
from typing import Literal

Label = Literal[0, 1]
Provenance = Literal["split_conformal", "adaptive_conformal"]
Direction = Literal["up", "down"]
DataRole = Literal["synthetic", "settlement_proxy"]
Failure = Literal["coverage_outside_tolerance"]
ZERO = Decimal(0)
ONE = Decimal(1)


def _unit(value: Decimal) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or not ZERO <= value <= ONE:
        raise ValueError("expected a finite Decimal in [0, 1]")


def _precision(*values: Decimal) -> int:
    places = [28]
    for value in values:
        exponent = value.as_tuple().exponent
        if isinstance(exponent, int):
            places.append(2 - exponent)
    return max(places)


@dataclass(frozen=True)
class Interval:
    lower: Decimal
    upper: Decimal

    def __post_init__(self) -> None:
        _unit(self.lower)
        _unit(self.upper)
        if self.lower > self.upper:
            raise ValueError("expected lower <= upper")


@dataclass(frozen=True)
class ProbabilityBounds(Interval):
    label: Provenance
    live_eligible: Literal[False] = field(init=False, default=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.label not in ("split_conformal", "adaptive_conformal"):
            raise ValueError("expected split_conformal or adaptive_conformal provenance")


def market_interval(*, bid: Decimal, ask: Decimal, calibration_uncertainty: Decimal) -> Interval:
    quote = Interval(bid, ask)
    _unit(calibration_uncertainty)
    with localcontext(prec=_precision(quote.lower, quote.upper, calibration_uncertainty)):
        return Interval(
            max(ZERO, quote.lower - calibration_uncertainty), min(ONE, quote.upper + calibration_uncertainty)
        )


def interval_entry(
    model: ProbabilityBounds, market: Interval, *, up_cost: Decimal, down_cost: Decimal
) -> Direction | None:
    _unit(up_cost)
    _unit(down_cost)
    with localcontext(prec=_precision(model.lower, model.upper, market.lower, market.upper, up_cost, down_cost)):
        if model.lower > market.upper + up_cost:
            return "up"
        if model.upper < market.lower - down_cost:
            return "down"
    return None


@dataclass(frozen=True)
class Prediction:
    labels: tuple[Label, ...]
    bounds: ProbabilityBounds


def predict(
    probability: Decimal, calibration_scores: tuple[Decimal, ...], alpha: Fraction, label: Provenance
) -> Prediction:
    _unit(probability)
    if not isinstance(alpha, Fraction):
        raise ValueError("expected a rational alpha")
    if label == "split_conformal" and not 0 < alpha < 1:
        raise ValueError("expected split conformal alpha in (0, 1)")
    if not calibration_scores:
        raise ValueError("expected at least one calibration score")
    for score in calibration_scores:
        _unit(score)
    return _predict(probability, sorted(calibration_scores), alpha, label)


def _predict(probability: Decimal, sorted_scores: list[Decimal], alpha: Fraction, label: Provenance) -> Prediction:
    rank = ceil((len(sorted_scores) + 1) * (1 - alpha))
    if rank <= 0:
        return Prediction((), ProbabilityBounds(ZERO, ONE, label))
    if rank > len(sorted_scores):
        return Prediction((0, 1), ProbabilityBounds(ZERO, ONE, label))

    radius = sorted_scores[rank - 1]
    with localcontext(prec=_precision(probability, radius)):
        candidates: tuple[tuple[Label, Decimal], ...] = ((0, probability), (1, ONE - probability))
        labels = tuple(outcome for outcome, score in candidates if score <= radius)
        bounds = (
            ProbabilityBounds(max(ZERO, probability - radius), min(ONE, probability + radius), label)
            if len(labels) == 1
            else ProbabilityBounds(ZERO, ONE, label)
        )
    return Prediction(labels, bounds)


@dataclass(frozen=True)
class Observation:
    predicted_ms: int
    resolved_ms: int
    probability: Decimal
    outcome: Label

    def __post_init__(self) -> None:
        if type(self.predicted_ms) is not int or type(self.resolved_ms) is not int:
            raise ValueError("expected integer prediction and resolution times")
        if not 0 <= self.predicted_ms < self.resolved_ms:
            raise ValueError("expected nonnegative prediction time before resolution")
        _unit(self.probability)
        if type(self.outcome) is not int or self.outcome not in (0, 1):
            raise ValueError("expected a binary integer outcome")

    @property
    def score(self) -> Decimal:
        with localcontext(prec=_precision(self.probability)):
            return ONE - self.probability if self.outcome == 1 else self.probability


@dataclass(frozen=True)
class MarketCalibration:
    window: int
    alpha: Decimal
    data_role: DataRole

    def __post_init__(self) -> None:
        if type(self.window) is not int or self.window < 1:
            raise ValueError("expected a positive integer market calibration window")
        _unit(self.alpha)
        if not ZERO < self.alpha < ONE:
            raise ValueError("expected market calibration alpha in (0, 1)")
        if self.data_role not in ("synthetic", "settlement_proxy"):
            raise ValueError("expected synthetic or settlement_proxy data")


@dataclass(frozen=True)
class MarketCalibrationEstimate:
    declaration: MarketCalibration
    as_of_ms: int
    window_start_ms: int
    mean_residual: Fraction
    half_width: Decimal
    history: Literal["exploratory"] = field(init=False, default="exploratory")
    float_fields: tuple[()] = field(init=False, default=())


def estimate_market_uncertainty(
    declaration: MarketCalibration, midpoint_observations: tuple[Observation, ...], *, as_of_ms: int
) -> MarketCalibrationEstimate:
    if type(as_of_ms) is not int or as_of_ms < 0:
        raise ValueError("expected a nonnegative integer market calibration cutoff")
    if any(
        left.predicted_ms >= right.predicted_ms for left, right in zip(midpoint_observations, midpoint_observations[1:])
    ):
        raise ValueError("expected strictly increasing midpoint timestamps")

    end = bisect_left(midpoint_observations, as_of_ms, key=lambda row: row.predicted_ms)
    if end < declaration.window:
        raise ValueError("expected a full market calibration window before the cutoff")
    window = midpoint_observations[end - declaration.window : end]
    if any(row.resolved_ms >= as_of_ms for row in window):
        raise ValueError("expected every market calibration outcome to resolve before the cutoff")

    mean_residual = sum((row.outcome - Fraction(row.probability) for row in window), Fraction()) / declaration.window
    squared_margin = 1 / (4 * declaration.window * Fraction(declaration.alpha))
    basis_points = 10_000
    scaled_bias = abs(mean_residual) * basis_points
    scaled_squared_margin = squared_margin * basis_points**2
    width = ceil(scaled_bias) + isqrt(scaled_squared_margin.numerator // scaled_squared_margin.denominator)
    width += (width - scaled_bias) ** 2 < scaled_squared_margin
    with localcontext(prec=28):
        half_width = Decimal(min(width, basis_points)) / basis_points
    return MarketCalibrationEstimate(declaration, as_of_ms, window[0].predicted_ms, mean_residual, half_width)


@dataclass(frozen=True)
class Variant:
    label: Provenance
    alpha: Decimal
    window: int
    gamma: Decimal | None

    def __post_init__(self) -> None:
        _unit(self.alpha)
        if not ZERO < self.alpha < ONE:
            raise ValueError("expected target alpha in (0, 1)")
        if type(self.window) is not int or self.window < 1:
            raise ValueError("expected a positive integer window")
        if self.label == "adaptive_conformal" and self.gamma is not None:
            _unit(self.gamma)
            if self.gamma > ZERO:
                return
        if self.label == "split_conformal" and self.gamma is None:
            return
        raise ValueError("expected split_conformal without gamma or adaptive_conformal with gamma in (0, 1]")


@dataclass(frozen=True)
class Declaration:
    variants: tuple[Variant, ...]
    block_size: int
    coverage_tolerance: Decimal
    data_role: DataRole

    def __post_init__(self) -> None:
        if (
            type(self.variants) is not tuple
            or not self.variants
            or any(not isinstance(variant, Variant) for variant in self.variants)
        ):
            raise ValueError("expected a nonempty tuple of declared variants")
        if len(set(self.variants)) != len(self.variants):
            raise ValueError("expected unique declared variants")
        if type(self.block_size) is not int or self.block_size < 1:
            raise ValueError("expected a positive integer block size")
        _unit(self.coverage_tolerance)
        if self.data_role not in ("synthetic", "settlement_proxy"):
            raise ValueError("expected synthetic or settlement_proxy data")


@dataclass(frozen=True)
class Trial:
    variant: Variant
    block_start_ms: int
    observations: int
    misses: int
    empty_sets: int
    singleton_sets: int
    failure: Failure | None

    @property
    def coverage(self) -> Fraction:
        return Fraction(self.observations - self.misses, self.observations)


@dataclass(frozen=True)
class Report:
    declaration: Declaration
    trials: tuple[Trial, ...]
    history: Literal["exploratory"] = field(init=False, default="exploratory")
    float_fields: tuple[()] = field(init=False, default=())


def study(declaration: Declaration, observations: tuple[Observation, ...]) -> Report:
    start = max(variant.window for variant in declaration.variants)
    if len(observations) <= start:
        raise ValueError("expected observations beyond the largest calibration window")
    if any(left.resolved_ms >= right.predicted_ms for left, right in zip(observations, observations[1:])):
        raise ValueError("expected each outcome to resolve before the next prediction")

    scores = tuple(row.score for row in observations)
    trials = tuple(
        trial
        for variant in declaration.variants
        for trial in _evaluate_variant(declaration, variant, observations, scores, start)
    )
    return Report(declaration, trials)


def _evaluate_variant(
    declaration: Declaration,
    variant: Variant,
    observations: tuple[Observation, ...],
    scores: tuple[Decimal, ...],
    start: int,
) -> list[Trial]:
    target = alpha = Fraction(variant.alpha)
    gamma = Fraction(variant.gamma) if variant.gamma is not None else None
    tolerance = Fraction(declaration.coverage_tolerance)
    calibration = sorted(scores[start - variant.window : start])
    trials = []
    for block_start in range(start, len(observations), declaration.block_size):
        block_end = min(block_start + declaration.block_size, len(observations))
        misses = empty_sets = singleton_sets = 0
        for index in range(block_start, block_end):
            row = observations[index]
            prediction = _predict(row.probability, calibration, alpha, variant.label)
            miss = row.outcome not in prediction.labels
            misses += miss
            empty_sets += not prediction.labels
            singleton_sets += len(prediction.labels) == 1
            if gamma is not None:
                alpha += gamma * (target - int(miss))
                calibration.pop(bisect_left(calibration, scores[index - variant.window]))
                insort(calibration, scores[index])
        count = block_end - block_start
        failure: Failure | None = (
            "coverage_outside_tolerance" if abs(Fraction(misses, count) - target) > tolerance else None
        )
        trials.append(
            Trial(variant, observations[block_start].predicted_ms, count, misses, empty_sets, singleton_sets, failure)
        )
    return trials
