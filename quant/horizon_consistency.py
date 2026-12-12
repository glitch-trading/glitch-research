from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Context, Decimal, DecimalException, Inexact, localcontext
from itertools import combinations
from math import isfinite, sqrt
from statistics import NormalDist
from typing import Literal


@dataclass(frozen=True)
class Contract:
    asset: Literal["BTC", "ETH", "SOL"]
    feed: str
    rule: str
    start_s: int
    end_s: int
    window_s: int
    strike: Decimal


@dataclass(frozen=True)
class Segment:
    contract: Contract
    close: Decimal


@dataclass(frozen=True)
class Estimate:
    contract: Contract
    as_of_s: int
    up: Decimal


@dataclass(frozen=True)
class PartialWindow:
    contract: Contract
    start_s: int
    end_s: int
    average: Decimal


@dataclass(frozen=True)
class Case:
    target: Contract
    as_of_s: int
    spot: Decimal
    segments: tuple[Segment, ...]
    estimate: Estimate
    partial_window: PartialWindow | None = None


@dataclass(frozen=True)
class Variant:
    sigma_per_sqrt_second: Decimal
    cost_probability: Decimal


@dataclass(frozen=True)
class Declaration:
    source: Literal["synthetic", "underlying_price_proxy", "verified_settlement"]
    variants: tuple[Variant, ...]


@dataclass(frozen=True)
class Result:
    implied_up: Decimal
    gap: Decimal
    above_cost: bool


@dataclass(frozen=True)
class Trial:
    case_index: int
    variant: Variant
    result: Result | None
    failure: str | None


@dataclass(frozen=True)
class Ordering:
    lower_strike_case: int
    higher_strike_case: int
    variant: Variant
    gap: Decimal | None
    above_cost: bool | None
    failure: Literal["arithmetic", "shared_strike_mismatch", "shared_partial_window_mismatch"] | None


@dataclass(frozen=True)
class Report:
    declaration: Declaration
    cases: tuple[Case, ...]
    trials: tuple[Trial, ...]
    ordering: tuple[Ordering, ...]
    purpose: Literal["diagnostic_only"] = field(init=False, default="diagnostic_only")
    live_eligible: Literal[False] = field(init=False, default=False)
    model: Literal["zero_drift_price_brownian_twap"] = field(init=False, default="zero_drift_price_brownian_twap")
    history: Literal["exploratory"] = field(init=False, default="exploratory")
    float_fields: tuple[str, ...] = field(
        init=False,
        default=(
            "effective_seconds",
            "sigma_per_sqrt_second",
            "weighted_displacement_numerator",
            "displacement",
            "scale",
            "z_score",
            "normal_cdf",
        ),
    )


FIVE_MINUTES = 300
WINDOW = 60
HORIZONS = (FIVE_MINUTES, 900, 14_400)


def _decimal(value: Decimal) -> bool:
    return isinstance(value, Decimal) and value.is_finite()


def _positive(value: Decimal) -> bool:
    return _decimal(value) and value > 0


def _probability(value: Decimal) -> bool:
    return _decimal(value) and 0 <= value <= 1


def _as_float(value: Decimal) -> float:
    converted = float(value)
    if not isfinite(converted) or Decimal(str(converted)) != value:
        raise ValueError("estimator input does not round-trip through float")
    return converted


def _rule(contract: Contract) -> tuple[str, str, str, int]:
    return contract.asset, contract.feed, contract.rule, contract.window_s


def _validate(case: Case) -> str | None:
    if (
        not isinstance(case, Case)
        or not isinstance(case.target, Contract)
        or not isinstance(case.segments, tuple)
        or any(not isinstance(leg, Segment) or not isinstance(leg.contract, Contract) for leg in case.segments)
    ):
        return "invalid_case"
    target = case.target
    if (
        target.asset not in ("BTC", "ETH", "SOL")
        or not all(isinstance(value, str) and value for value in (target.feed, target.rule))
        or type(target.window_s) is not int
        or target.window_s != WINDOW
    ):
        return "window_mismatch"
    if any(type(t) is not int for t in (target.start_s, target.end_s, case.as_of_s)):
        return "segment_mismatch"
    window_start = target.end_s - WINDOW
    if (
        target.start_s < 0
        or target.end_s - target.start_s not in HORIZONS
        or not target.start_s <= case.as_of_s < target.end_s
        or (case.as_of_s < window_start and (case.as_of_s - target.start_s) % FIVE_MINUTES)
        or len(case.segments) != (case.as_of_s - target.start_s) // FIVE_MINUTES
    ):
        return "segment_mismatch"
    if not _positive(case.spot) or not _positive(target.strike):
        return "invalid_price"
    if (
        not isinstance(case.estimate, Estimate)
        or case.estimate.contract != target
        or type(case.estimate.as_of_s) is not int
        or case.estimate.as_of_s != case.as_of_s
        or not _probability(case.estimate.up)
    ):
        return "estimate_mismatch"
    partial = case.partial_window
    if case.as_of_s > window_start:
        if (
            not isinstance(partial, PartialWindow)
            or partial.contract != target
            or type(partial.start_s) is not int
            or type(partial.end_s) is not int
            or (partial.start_s, partial.end_s) != (window_start, case.as_of_s)
        ):
            return "partial_window_mismatch"
        if not _positive(partial.average):
            return "invalid_price"
    elif partial is not None:
        return "partial_window_mismatch"
    previous = target.strike
    for index, segment in enumerate(case.segments):
        start = target.start_s + index * FIVE_MINUTES
        leg = segment.contract
        if type(leg.window_s) is not int or _rule(leg) != _rule(target):
            return "window_mismatch"
        if (
            type(leg.start_s) is not int
            or type(leg.end_s) is not int
            or (leg.start_s, leg.end_s)
            != (
                start,
                start + FIVE_MINUTES,
            )
        ):
            return "segment_mismatch"
        if not _positive(leg.strike) or not _positive(segment.close):
            return "invalid_price"
        if leg.strike != previous:
            return "strike_mismatch"
        previous = segment.close
    return None


def _evaluate(case: Case, variant: Variant) -> Result:
    remaining = case.target.end_s - case.as_of_s
    with localcontext(Context(prec=34, traps=[Inexact])):
        displacement_from_spot = case.spot - case.target.strike
        partial = case.partial_window
        if partial is None:
            effective_seconds = remaining - WINDOW + WINDOW / 3
            displacement = _as_float(displacement_from_spot)
        else:
            effective_seconds = remaining**3 / (3 * WINDOW**2)
            observed = WINDOW - remaining
            weighted_displacement_numerator = (
                observed * (partial.average - case.target.strike) + remaining * displacement_from_spot
            )
            displacement = _as_float(weighted_displacement_numerator) / WINDOW
        scale = _as_float(variant.sigma_per_sqrt_second) * sqrt(effective_seconds)
        if not isfinite(scale) or scale == 0:
            raise ValueError("estimator scale must be finite and positive")
        probability = NormalDist().cdf(displacement / scale)
        implied_up = Decimal(str(probability))
        if _as_float(implied_up) != probability:
            raise ValueError("estimator result does not round-trip through Decimal")
        gap = abs(implied_up - case.estimate.up)
    return Result(implied_up, gap, gap > variant.cost_probability)


def _ordering(variant: Variant, rows: list[tuple[int, Case]]) -> tuple[Ordering, ...]:
    checks: list[Ordering] = []
    anchors = {index: (case.target.strike, *(leg.close for leg in case.segments)) for index, case in rows}
    for (first_index, first), (second_index, second) in combinations(rows, 2):
        a, b = first.target, second.target
        if _rule(a) != _rule(b) or a.end_s != b.end_s or first.as_of_s != second.as_of_s or first.spot != second.spot:
            continue
        if a.strike > b.strike:
            first_index, first, second_index, second = second_index, second, first_index, first
        first_anchors, second_anchors = anchors[first_index], anchors[second_index]
        shared_count = min(len(first_anchors), len(second_anchors))
        if first_anchors[-shared_count:] != second_anchors[-shared_count:]:
            checks.append(Ordering(first_index, second_index, variant, None, None, "shared_strike_mismatch"))
            continue
        first_partial, second_partial = first.partial_window, second.partial_window
        if first_partial is not None and second_partial is not None and first_partial.average != second_partial.average:
            checks.append(Ordering(first_index, second_index, variant, None, None, "shared_partial_window_mismatch"))
            continue
        try:
            with localcontext(Context(prec=34, traps=[Inexact])):
                difference = second.estimate.up - first.estimate.up
                gap = abs(difference) if a.strike == b.strike else max(Decimal(0), difference)
        except DecimalException:
            checks.append(Ordering(first_index, second_index, variant, None, None, "arithmetic"))
        else:
            checks.append(Ordering(first_index, second_index, variant, gap, gap > variant.cost_probability, None))
    return tuple(checks)


def evaluate(declaration: Declaration, cases: tuple[Case, ...]) -> Report:
    if declaration.source not in ("synthetic", "underlying_price_proxy", "verified_settlement"):
        raise ValueError("expected synthetic, underlying_price_proxy or verified_settlement provenance")
    if (
        not isinstance(declaration.variants, tuple)
        or not declaration.variants
        or any(
            not isinstance(variant, Variant)
            or not _positive(variant.sigma_per_sqrt_second)
            or not _probability(variant.cost_probability)
            for variant in declaration.variants
        )
        or len(set(declaration.variants)) != len(declaration.variants)
    ):
        raise ValueError("expected unique declared variants with positive volatility and costs in [0, 1]")
    if not isinstance(cases, tuple) or not cases:
        raise ValueError("expected a nonempty tuple of cases")

    failures = tuple(_validate(case) for case in cases)
    trials: list[Trial] = []
    ordering: list[Ordering] = []
    for variant in declaration.variants:
        successful: list[tuple[int, Case]] = []
        for index, (case, failure) in enumerate(zip(cases, failures, strict=True)):
            if failure is not None:
                trials.append(Trial(index, variant, None, failure))
                continue
            try:
                result = _evaluate(case, variant)
            except (DecimalException, ValueError, OverflowError):
                trials.append(Trial(index, variant, None, "arithmetic"))
            else:
                trials.append(Trial(index, variant, result, None))
                successful.append((index, case))
        ordering.extend(_ordering(variant, successful))
    return Report(declaration, cases, tuple(trials), tuple(ordering))
