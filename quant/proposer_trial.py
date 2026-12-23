from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from typing import Literal, get_args

from scipy.stats import fisher_exact  # type: ignore[import-untyped]

from quant.proposer_gates import GateRun, check_gate_parity

Arm = Literal["model", "human", "random"]
Review = Literal["accepted", "rejected"]
Verdict = Literal["passed", "failed", "contaminated", "blocked"]
Decision = Literal["adopt", "adopt_for_ideation_only", "do_not_build"]
ARMS: tuple[Arm, ...] = ("model", "human", "random")
CONTROLS: tuple[Arm, ...] = ("human", "random")


@dataclass(frozen=True)
class ProposerStudyDeclaration:
    declared_at_ms: int
    trials_per_arm: int
    models: tuple[str, ...]
    cost_budget_usd: Decimal
    random_seed: int
    alpha: Fraction
    minimum_lift: Fraction

    def __post_init__(self) -> None:
        if type(self.declared_at_ms) is not int or self.declared_at_ms < 0:
            raise ValueError("expected nonnegative declaration milliseconds")
        if type(self.trials_per_arm) is not int or self.trials_per_arm < 1:
            raise ValueError("expected a positive number of trials per arm")
        if not self.models or len(set(self.models)) != len(self.models) or not all(m.strip() for m in self.models):
            raise ValueError("expected unique nonempty model identifiers")
        if not isinstance(self.cost_budget_usd, Decimal) or not self.cost_budget_usd.is_finite():
            raise ValueError("expected a finite Decimal cost budget")
        if self.cost_budget_usd <= 0:
            raise ValueError("expected a positive cost budget")
        if type(self.random_seed) is not int:
            raise ValueError("expected an integer random seed")
        if not isinstance(self.alpha, Fraction) or not 0 < self.alpha < 1:
            raise ValueError("expected alpha as a Fraction in (0, 1)")
        if not isinstance(self.minimum_lift, Fraction) or not 0 <= self.minimum_lift < 1:
            raise ValueError("expected minimum lift as a Fraction in [0, 1)")

    @property
    def sha256(self) -> str:
        encoded = json.dumps(asdict(self), default=str, sort_keys=True, separators=(",", ":"))
        return sha256(encoded.encode()).hexdigest()


@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    arm: Arm
    drafted_at_ms: int
    hypothesis: str
    mechanism: str
    falsifier: str
    review: Review
    verdict: Verdict | None
    model: str | None
    tokens: int
    cost_usd: Decimal


@dataclass(frozen=True)
class ArmResult:
    arm: Arm
    trials: int
    accepted: int
    validated: int
    validated_per_trial: Fraction
    tokens: int
    cost_usd: Decimal
    cost_per_validated_usd: Decimal | None


@dataclass(frozen=True)
class ControlComparison:
    control: Arm
    lift: Fraction
    p_value: float


@dataclass(frozen=True)
class ProposerStudyReport:
    declaration_sha256: str
    arms: tuple[ArmResult, ...]
    comparisons: tuple[ControlComparison, ...]
    decision: Decision
    gate_runs: tuple[GateRun, ...]


def check_prompt(prompt: str, withheld: tuple[str, ...]) -> str:
    if not withheld or not all(item.strip() for item in withheld):
        raise ValueError("expected nonempty withheld result markers")
    folded = prompt.casefold()
    leaked = sum(item.strip().casefold() in folded for item in withheld)
    if leaked:
        raise ValueError(f"prompt contains {leaked} withheld result marker(s)")
    return sha256(prompt.encode()).hexdigest()


def random_control(declaration: ProposerStudyDeclaration, grid: tuple[str, ...]) -> tuple[str, ...]:
    if len(set(grid)) != len(grid) or len(grid) < declaration.trials_per_arm:
        raise ValueError("expected a grid of unique specs at least as large as the arm")
    return tuple(random.Random(declaration.random_seed).sample(grid, declaration.trials_per_arm))


def check_proposal(declaration: ProposerStudyDeclaration, p: Proposal) -> None:
    if p.arm not in ARMS:
        raise ValueError(f"unknown arm {p.arm!r}")
    if p.review not in get_args(Review) or (p.verdict is not None and p.verdict not in get_args(Verdict)):
        raise ValueError(f"{p.proposal_id} has an unknown review or verdict")
    if p.drafted_at_ms < declaration.declared_at_ms:
        raise ValueError(f"{p.proposal_id} was drafted before the study was declared")
    if not (p.hypothesis.strip() and p.mechanism.strip() and p.falsifier.strip()):
        raise ValueError(f"{p.proposal_id} lacks a hypothesis, mechanism or falsifier")
    if (p.review == "accepted") != (p.verdict is not None):
        raise ValueError(f"{p.proposal_id}: only accepted proposals enter the gates, and all of them must")
    tokens_ok = type(p.tokens) is int and p.tokens >= 0
    if not (tokens_ok and isinstance(p.cost_usd, Decimal) and p.cost_usd.is_finite() and p.cost_usd >= 0):
        raise ValueError(f"{p.proposal_id} has invalid token or Decimal cost accounting")
    if p.arm == "model" and p.model not in declaration.models:
        raise ValueError(f"{p.proposal_id} used an undeclared model")
    if p.arm != "model" and (p.model is not None or p.tokens or p.cost_usd):
        raise ValueError(f"{p.proposal_id} is a control but records model usage")


def _check(declaration: ProposerStudyDeclaration, proposals: tuple[Proposal, ...]) -> None:
    if len({p.proposal_id for p in proposals}) != len(proposals):
        raise ValueError("expected unique proposal identifiers")
    for p in proposals:
        check_proposal(declaration, p)
    for arm in ARMS:
        if sum(p.arm == arm for p in proposals) != declaration.trials_per_arm:
            raise ValueError(f"expected exactly {declaration.trials_per_arm} trials in the {arm} arm")
    if sum(p.cost_usd for p in proposals) > declaration.cost_budget_usd:
        raise ValueError("model spend exceeded the declared budget")


def arm_result(arm: Arm, trials: int, accepted: int, validated: int, tokens: int, cost: Decimal) -> ArmResult:
    return ArmResult(
        arm=arm,
        trials=trials,
        accepted=accepted,
        validated=validated,
        validated_per_trial=Fraction(validated, trials),
        tokens=tokens,
        cost_usd=cost,
        cost_per_validated_usd=cost / validated if validated else None,
    )


def _arm(arm: Arm, proposals: tuple[Proposal, ...]) -> ArmResult:
    rows = [p for p in proposals if p.arm == arm]
    return arm_result(
        arm,
        trials=len(rows),
        accepted=sum(p.review == "accepted" for p in rows),
        validated=sum(p.verdict == "passed" for p in rows),
        tokens=sum(p.tokens for p in rows),
        cost=sum((p.cost_usd for p in rows), Decimal(0)),
    )


def decide(declaration: ProposerStudyDeclaration, comparisons: tuple[ControlComparison, ...]) -> Decision:
    if all(c.lift >= declaration.minimum_lift and c.p_value <= declaration.alpha for c in comparisons):
        return "adopt"
    if all(c.lift > 0 for c in comparisons):
        return "adopt_for_ideation_only"
    return "do_not_build"


def compare(arms: tuple[ArmResult, ...]) -> tuple[ControlComparison, ...]:
    results = {a.arm: a for a in arms}
    model = results["model"]
    comparisons = []
    for control in CONTROLS:
        other = results[control]
        table = [
            [model.validated, model.trials - model.validated],
            [other.validated, other.trials - other.validated],
        ]
        p_value = float(fisher_exact(table, alternative="greater").pvalue)
        comparisons.append(ControlComparison(control, model.validated_per_trial - other.validated_per_trial, p_value))
    return tuple(comparisons)


def evaluate_proposer_study(
    declaration: ProposerStudyDeclaration, proposals: tuple[Proposal, ...], gate_runs: tuple[GateRun, ...]
) -> ProposerStudyReport:
    _check(declaration, proposals)
    check_gate_parity(proposals, gate_runs)
    arms = tuple(_arm(arm, proposals) for arm in ARMS)
    comparisons = compare(arms)
    return ProposerStudyReport(declaration.sha256, arms, comparisons, decide(declaration, comparisons), gate_runs)
