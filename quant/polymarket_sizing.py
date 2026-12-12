from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, Context, Decimal, localcontext
from typing import Literal

ZERO = Decimal(0)
ONE = Decimal(1)
TRANCHE_CAP = Decimal(5)
LADDER = (Decimal(".04"), Decimal(".06"), Decimal(".08"))
KELLY_FRACTIONS = (Decimal(".25"), Decimal(".5"))
SizingStatus = Literal["sized", "edge", "tranche_limit", "after_loss", "below_minimum"]


def _nonnegative_decimal(name: str, value: Decimal) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or value < ZERO:
        raise ValueError(f"{name} must be a nonnegative finite Decimal")


@dataclass(frozen=True)
class KellyDeclaration:
    fraction: Decimal
    slope: Decimal

    def __post_init__(self) -> None:
        _nonnegative_decimal("fraction", self.fraction)
        _nonnegative_decimal("slope", self.slope)
        if self.fraction not in KELLY_FRACTIONS:
            raise ValueError("fraction must be quarter or half Kelly")
        if self.slope > ONE:
            raise ValueError("out-of-sample shrinkage slope must be in [0, 1]")


@dataclass(frozen=True)
class SizingInputs:
    p_lb: Decimal
    all_in_cost: Decimal
    bankroll: Decimal
    shared_cash_remaining: Decimal
    condition_cash_committed: Decimal
    depth: Decimal
    minimum_size: Decimal
    size_tick: Decimal
    tranches_taken: int
    after_loss: bool

    def __post_init__(self) -> None:
        for name, value in (
            ("p_lb", self.p_lb),
            ("all_in_cost", self.all_in_cost),
            ("bankroll", self.bankroll),
            ("shared_cash_remaining", self.shared_cash_remaining),
            ("condition_cash_committed", self.condition_cash_committed),
            ("depth", self.depth),
            ("minimum_size", self.minimum_size),
            ("size_tick", self.size_tick),
        ):
            _nonnegative_decimal(name, value)
        if self.p_lb > ONE:
            raise ValueError("p_lb must be in [0, 1]")
        if not ZERO < self.all_in_cost < ONE:
            raise ValueError("all_in_cost must be in (0, 1)")
        if not self.minimum_size or not self.size_tick:
            raise ValueError("minimum_size and size_tick must be positive")
        if type(self.tranches_taken) is not int or not 0 <= self.tranches_taken <= len(LADDER):
            raise ValueError("tranches_taken must be an integer in [0, 3]")
        if type(self.after_loss) is not bool:
            raise ValueError("after_loss must be a boolean")


@dataclass(frozen=True)
class SizingDecision:
    status: SizingStatus
    fraction: Decimal
    shares: Decimal
    cash: Decimal


def size_tranche(declaration: KellyDeclaration, inputs: SizingInputs) -> SizingDecision:
    values = (
        declaration.slope,
        inputs.p_lb,
        inputs.all_in_cost,
        inputs.bankroll,
        inputs.shared_cash_remaining,
        inputs.condition_cash_committed,
        inputs.depth,
        inputs.size_tick,
    )
    precision = 28 + sum(
        max(0, value.adjusted() + 1) + max(0, -int(value.as_tuple().exponent)) for value in values if value
    )
    with localcontext(Context(prec=precision)):
        edge = inputs.p_lb - inputs.all_in_cost
        payout_profit = ONE - inputs.all_in_cost
        fractional_edge = max(ZERO, edge) * declaration.slope * declaration.fraction
        with localcontext(Context(prec=28, rounding=ROUND_DOWN)):
            fraction = fractional_edge / payout_profit

        if inputs.after_loss:
            return SizingDecision("after_loss", fraction, ZERO, ZERO)
        if inputs.tranches_taken == len(LADDER):
            return SizingDecision("tranche_limit", fraction, ZERO, ZERO)
        if edge < LADDER[inputs.tranches_taken]:
            return SizingDecision("edge", fraction, ZERO, ZERO)

        share_cash = inputs.all_in_cost * payout_profit
        cash_limit_scaled = min(
            inputs.bankroll * fractional_edge - inputs.condition_cash_committed * payout_profit,
            inputs.shared_cash_remaining * payout_profit,
            min(inputs.depth, TRANCHE_CAP) * share_cash,
        )
        ticks = max(ZERO, cash_limit_scaled) // (inputs.size_tick * share_cash)
        shares = ticks * inputs.size_tick
        if shares < inputs.minimum_size:
            return SizingDecision("below_minimum", fraction, ZERO, ZERO)
        return SizingDecision("sized", fraction, shares, shares * inputs.all_in_cost)
