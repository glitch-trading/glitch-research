from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, Context, Decimal, localcontext
from itertools import product
from math import prod

ZERO = Decimal(0)
ONE = Decimal(1)
PRECISION = Decimal("1e-18")
STAKE_PRECISION = Decimal("1e-60")
OPTIMALITY_TOLERANCE = Decimal("1e-10")


def _amount(value: Decimal) -> None:
    if (
        not isinstance(value, Decimal)
        or not value.is_finite()
        or not ZERO <= value <= Decimal("1e18")
        or value != value.quantize(PRECISION, context=Context(prec=40))
    ):
        raise ValueError("expected a nonnegative Decimal up to 1e18 with at most 18 fractional places")


@dataclass(frozen=True)
class Binary:
    price: Decimal
    fee: Decimal
    cap: Decimal

    def __post_init__(self) -> None:
        for value in (self.price, self.fee, self.cap):
            _amount(value)
        if not ZERO < self.price or Context(prec=40).add(self.price, self.fee) >= ONE:
            raise ValueError("expected positive price and all-in cost below unit payout")


@dataclass(frozen=True)
class JointConfig:
    bankroll: Decimal
    budget: Decimal

    def __post_init__(self) -> None:
        _amount(self.bankroll)
        _amount(self.budget)
        if self.budget >= self.bankroll:
            raise ValueError("budget must leave positive cash in the all-adverse outcome")


@dataclass(frozen=True)
class Allocation:
    stakes: tuple[Decimal, ...]
    all_adverse_loss: Decimal
    stressed_expected_loss: Decimal
    joint_expected_log_growth: Decimal


@dataclass(frozen=True)
class Comparison:
    joint: Allocation
    independent: Allocation
    equal_clips: Allocation
    baseline_all_adverse_probability: Decimal
    stressed_all_adverse_probability: Decimal


@dataclass(frozen=True)
class _Scenario:
    probability: Decimal
    returns: tuple[Decimal, ...]


def _solve(config: JointConfig, caps: tuple[Decimal, ...], scenarios: tuple[_Scenario, ...]) -> tuple[Decimal, ...]:
    balances = [*([ZERO] * len(caps)), config.budget]
    limits = (*caps, config.budget)
    for _ in range(2_000):
        wealth = [
            config.bankroll + sum((stake * payoff for stake, payoff in zip(balances, row.returns, strict=True)), ZERO)
            for row in scenarios
        ]
        gradients = [
            sum((row.probability * row.returns[i] / total for row, total in zip(scenarios, wealth, strict=True)), ZERO)
            for i in range(len(balances))
        ]
        receivers = [i for i, balance in enumerate(balances) if balance < limits[i]]
        donors = [i for i, balance in enumerate(balances) if balance > ZERO]
        if not receivers or not donors:
            return tuple(balances[:-1])
        receiver = max(receivers, key=gradients.__getitem__)
        donor = min(donors, key=gradients.__getitem__)
        if (gradients[receiver] - gradients[donor]) * config.budget <= OPTIMALITY_TOLERANCE:
            return tuple(balances[:-1])

        step_limit = min(limits[receiver] - balances[receiver], balances[donor])
        slope_terms = [
            (row.probability, row.returns[receiver] - row.returns[donor], total)
            for row, total in zip(scenarios, wealth, strict=True)
        ]

        def slope(step: Decimal) -> Decimal:
            return sum((p * delta / (total + step * delta) for p, delta, total in slope_terms), ZERO)

        step = step_limit
        if slope(step_limit) < ZERO:
            low, high = ZERO, step_limit
            for _ in range(200):
                middle = (low + high) / 2
                derivative = slope(middle)
                if abs(derivative) * config.budget <= OPTIMALITY_TOLERANCE / 10:
                    low = high = middle
                    break
                if derivative > ZERO:
                    low = middle
                else:
                    high = middle
            step = (low + high) / 2
        balances[receiver] += step
        balances[donor] -= step
    raise ArithmeticError("joint sizing did not reach the optimality tolerance")


def _equal_clips(budget: Decimal, caps: tuple[Decimal, ...]) -> tuple[Decimal, ...]:
    clip = ZERO
    for remaining, cap in zip(range(len(caps), 0, -1), sorted(caps), strict=True):
        clip = budget / remaining
        if clip <= cap:
            break
        budget -= cap
    return tuple(min(clip, cap) for cap in caps)


def compare(
    config: JointConfig,
    binaries: tuple[Binary, ...],
    probabilities: tuple[Decimal, ...],
    adverse_probability: Decimal,
) -> Comparison:
    if not 1 <= len(binaries) <= 9 or len(probabilities) != 2 ** len(binaries):
        raise ValueError("expected 1 to 9 binaries and one probability per loss/win bit vector")
    with localcontext(Context(prec=192)):
        return _compare(config, binaries, probabilities, adverse_probability)


def _loss_marginals(outcomes: tuple[tuple[bool, ...], ...], probabilities: tuple[Decimal, ...]) -> tuple[Decimal, ...]:
    for probability in probabilities:
        _amount(probability)
        if probability > ONE:
            raise ValueError("expected probabilities in [0, 1]")
    if sum(probabilities, ZERO) != ONE:
        raise ValueError("joint outcome probabilities must sum to one")
    return tuple(
        sum((p for p, outcome in zip(probabilities, outcomes, strict=True) if not outcome[i]), ZERO)
        for i in range(len(outcomes[0]))
    )


def _compare(
    config: JointConfig,
    binaries: tuple[Binary, ...],
    probabilities: tuple[Decimal, ...],
    adverse_probability: Decimal,
) -> Comparison:
    outcomes = tuple(product((False, True), repeat=len(binaries)))
    losses = _loss_marginals(outcomes, probabilities)
    _amount(adverse_probability)
    if not probabilities[0] <= adverse_probability <= min(losses):
        raise ValueError("stress probability must lie between baseline all-adverse mass and its marginal upper bound")
    marginals = tuple(ONE - loss for loss in losses)

    independent_probabilities = tuple(
        prod((p if win else ONE - p for p, win in zip(marginals, outcome, strict=True)), start=ONE)
        for outcome in outcomes
    )
    returns = tuple(
        tuple(
            ONE / (binary.price + binary.fee) - ONE if win else -ONE
            for binary, win in zip(binaries, outcome, strict=True)
        )
        + (ZERO,)
        for outcome in outcomes
    )
    joint = tuple(_Scenario(p, payoff) for p, payoff in zip(probabilities, returns, strict=True) if p)
    independent = tuple(_Scenario(p, payoff) for p, payoff in zip(independent_probabilities, returns, strict=True) if p)
    caps = tuple(min(binary.cap, config.budget) for binary in binaries)

    def report(raw_stakes: tuple[Decimal, ...]) -> Allocation:
        stakes = tuple(stake.quantize(STAKE_PRECISION, rounding=ROUND_DOWN) for stake in raw_stakes)
        loss = sum(stakes, ZERO)
        growth = sum(
            (
                row.probability
                * (
                    ONE
                    + sum((stake * payoff for stake, payoff in zip(stakes, row.returns[:-1], strict=True)), ZERO)
                    / config.bankroll
                ).ln()
                for row in joint
            ),
            ZERO,
        )
        return Allocation(stakes, loss, loss * adverse_probability, growth)

    joint_stakes = _solve(config, caps, joint)
    return Comparison(
        report(joint_stakes),
        report(joint_stakes if joint == independent else _solve(config, caps, independent)),
        report(_equal_clips(config.budget, caps)),
        probabilities[0],
        adverse_probability,
    )
