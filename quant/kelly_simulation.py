from __future__ import annotations

import json
from argparse import ArgumentParser
from dataclasses import asdict, dataclass, field
from decimal import Context, Decimal, DecimalException, localcontext
from fractions import Fraction
from random import Random
from typing import Literal

from quant.polymarket_sizing import (
    ONE,
    ZERO,
    BayesianKelly,
    DrawdownKelly,
    KellyDeclaration,
    RobustKelly,
    SizingDecision,
    SizingInputs,
    SizingPolicy,
    size_tranche,
)
from quant.uncertainty import Interval, MarketCalibration, Observation, estimate_market_uncertainty


@dataclass(frozen=True)
class SimulationDeclaration:
    policies: tuple[SizingPolicy, ...]
    true_probabilities: tuple[Decimal, ...]
    inputs: SizingInputs
    wealth_floor: Decimal
    ruin_floor: Decimal
    seed: int
    paths: int
    pool_days: int
    days_per_path: int
    resolutions_per_day: int

    def __post_init__(self) -> None:
        if (
            type(self.policies) is not tuple
            or not self.policies
            or any(
                type(policy) not in (KellyDeclaration, DrawdownKelly, RobustKelly, BayesianKelly)
                for policy in self.policies
            )
            or len(set(self.policies)) != len(self.policies)
        ):
            raise ValueError("expected a nonempty tuple of unique Kelly policies")
        if type(self.true_probabilities) is not tuple or not self.true_probabilities:
            raise ValueError("expected a nonempty tuple of true probabilities")
        for probability in self.true_probabilities:
            Interval(probability, probability)
        if len(set(self.true_probabilities)) != len(self.true_probabilities):
            raise ValueError("expected unique true probabilities")
        Interval(self.ruin_floor, self.wealth_floor)
        if not ZERO < self.ruin_floor < self.wealth_floor < ONE:
            raise ValueError("expected 0 < ruin_floor < wealth_floor < 1")
        if not isinstance(self.inputs, SizingInputs):
            raise ValueError("expected sizing inputs")
        if any(
            type(n) is not int or n < 1
            for n in (self.paths, self.pool_days, self.days_per_path, self.resolutions_per_day)
        ):
            raise ValueError("expected positive integer simulation counts")
        if type(self.seed) is not int:
            raise ValueError("expected an integer seed")


@dataclass(frozen=True)
class SimulationResult:
    tranche: SizingDecision
    mean_final_wealth: Decimal
    mean_peak_drawdown: Decimal
    wealth_floor_breaches: int
    ruin_floor_breaches: int


@dataclass(frozen=True)
class SimulationTrial:
    policy: SizingPolicy
    true_probability: Decimal
    result: SimulationResult | None
    failure: Literal["decimal_arithmetic"] | None


@dataclass(frozen=True)
class SimulationReport:
    declaration: SimulationDeclaration
    trials: tuple[SimulationTrial, ...]
    data_role: Literal["synthetic"] = field(init=False, default="synthetic")
    history: Literal["exploratory"] = field(init=False, default="exploratory")
    method: str = field(
        init=False, default="Target fractions on resampled synthetic days. Tranche decisions apply the shared caps."
    )
    float_fields: tuple[()] = field(init=False, default=())


def _bootstrap_days(declaration: SimulationDeclaration, probability: Decimal) -> tuple[tuple[bool, ...], ...]:
    rng = Random(declaration.seed)
    chance = Fraction(probability)
    days = tuple(
        tuple(rng.randrange(chance.denominator) < chance.numerator for _ in range(declaration.resolutions_per_day))
        for _ in range(declaration.pool_days)
    )
    return tuple(
        tuple(won for _ in range(declaration.days_per_path) for won in rng.choice(days))
        for _ in range(declaration.paths)
    )


def _trial(
    declaration: SimulationDeclaration, policy: SizingPolicy, paths: tuple[tuple[bool, ...], ...]
) -> SimulationResult:
    tranche = size_tranche(policy, declaration.inputs)
    fraction = tranche.fraction
    cost = declaration.inputs.all_in_cost
    win_factor = ONE + fraction * (ONE - cost) / cost
    loss_factor = ONE - fraction
    total_final = total_drawdown = ZERO
    floor_hits = ruin_hits = 0

    for outcomes in paths:
        wealth = peak = minimum = ONE
        drawdown = ZERO
        for won in outcomes:
            wealth *= win_factor if won else loss_factor
            peak = max(peak, wealth)
            minimum = min(minimum, wealth)
            drawdown = max(drawdown, ONE - wealth / peak)
        total_final += wealth
        total_drawdown += drawdown
        floor_hits += minimum < declaration.wealth_floor
        ruin_hits += minimum < declaration.ruin_floor
    return SimulationResult(tranche, total_final / len(paths), total_drawdown / len(paths), floor_hits, ruin_hits)


def run(declaration: SimulationDeclaration) -> SimulationReport:
    samples = tuple(_bootstrap_days(declaration, p) for p in declaration.true_probabilities)
    trials = []
    with localcontext(Context(prec=50)):
        for policy in declaration.policies:
            for probability, paths in zip(declaration.true_probabilities, samples, strict=True):
                try:
                    result = _trial(declaration, policy, paths)
                except DecimalException:
                    trials.append(SimulationTrial(policy, probability, None, "decimal_arithmetic"))
                else:
                    trials.append(SimulationTrial(policy, probability, result, None))
    return SimulationReport(declaration, tuple(trials))


def synthetic_declaration() -> SimulationDeclaration:
    p = Decimal(".65")
    count = 400
    observations = tuple(Observation(2 * i, 2 * i + 1, p, 1 if i % 20 < 13 else 0) for i in range(count))
    calibration = estimate_market_uncertainty(
        MarketCalibration(count, Decimal(".1"), "synthetic"), observations, as_of_ms=2 * count
    )
    return SimulationDeclaration(
        policies=(
            KellyDeclaration(Decimal(".25"), ONE),
            DrawdownKelly(Decimal(".8"), Decimal(".1")),
            RobustKelly(Decimal(".73"), calibration),
            BayesianKelly(Decimal(".67")),
        ),
        true_probabilities=(p, Decimal(".58"), Decimal(".49")),
        inputs=SizingInputs(
            p, Decimal(".5"), Decimal(40), Decimal(10), ZERO, Decimal(10), Decimal(".25"), Decimal(".25"), 0, False
        ),
        wealth_floor=Decimal(".8"),
        ruin_floor=Decimal(".1"),
        seed=25,
        paths=1000,
        pool_days=2000,
        days_per_path=40,
        resolutions_per_day=4,
    )


def main() -> None:
    parser = ArgumentParser(
        description="Compare declared binary Kelly fractions on synthetic day blocks. "
        "Wealth paths use target fractions; the report also records the capped first tranche."
    )
    parser.parse_args()
    print(json.dumps(asdict(run(synthetic_declaration())), default=str, allow_nan=False))


if __name__ == "__main__":
    main()
