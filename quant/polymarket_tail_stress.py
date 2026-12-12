from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from itertools import product
from math import ceil
from typing import Literal

from quant.polymarket_joint_sizing import PRECISION, _loss_marginals

type EvidenceSource = Literal["synthetic", "settlement", "venue_candle_proxy"]


@dataclass(frozen=True)
class TailWindow:
    start_at: int
    freeze_at: int
    minimum_conditioning_hits: int
    comonotonic_pseudocount: int
    source: EvidenceSource

    def __post_init__(self) -> None:
        if type(self.start_at) is not int or type(self.freeze_at) is not int or not 0 <= self.start_at < self.freeze_at:
            raise ValueError("expected nonnegative integer timestamps with start before freeze")
        if (
            type(self.minimum_conditioning_hits) is not int
            or self.minimum_conditioning_hits < 1
            or type(self.comonotonic_pseudocount) is not int
            or self.comonotonic_pseudocount < 0
        ):
            raise ValueError("expected a positive conditioning minimum and a nonnegative integer pseudocount")
        if self.source not in ("synthetic", "settlement", "venue_candle_proxy"):
            raise ValueError("expected synthetic, settlement or venue_candle_proxy evidence")


@dataclass(frozen=True)
class TailObservation:
    slot_at: int
    available_at: int
    wins: tuple[bool, ...]

    def __post_init__(self) -> None:
        if (
            type(self.slot_at) is not int
            or type(self.available_at) is not int
            or not 0 <= self.slot_at <= self.available_at
        ):
            raise ValueError("expected nonnegative integer timestamps with slot no later than availability")
        if (
            type(self.wins) is not tuple
            or not 1 <= len(self.wins) <= 9
            or any(type(win) is not bool for win in self.wins)
        ):
            raise ValueError("expected an immutable vector of 1 to 9 boolean outcomes")


@dataclass(frozen=True)
class TailStress:
    window: TailWindow
    observations: int
    all_adverse_hits: int
    conditioning_hits: int
    comonotonic_probability: Decimal
    stressed_probability: Decimal


def fit_tail_stress(
    window: TailWindow, history: Iterable[TailObservation], probabilities: tuple[Decimal, ...]
) -> TailStress:
    count = len(probabilities)
    width = count.bit_length() - 1
    if not 1 <= width <= 9 or count != 2**width:
        raise ValueError("expected a complete joint outcome law for 1 to 9 binaries")

    with localcontext(Context(prec=40)):
        outcomes = tuple(product((False, True), repeat=width))
        upper = min(_loss_marginals(outcomes, probabilities))
        slots: set[int] = set()
        losses = [0] * width
        all_adverse = 0
        for row in history:
            if row.slot_at < window.start_at or row.available_at >= window.freeze_at:
                continue
            if row.slot_at in slots or len(row.wins) != width:
                raise ValueError("expected unique frozen slots with one outcome per binary")
            slots.add(row.slot_at)
            for i, win in enumerate(row.wins):
                losses[i] += not win
            all_adverse += not any(row.wins)

        conditioning_hits = min(losses)
        if conditioning_hits < window.minimum_conditioning_hits:
            raise ValueError("insufficient adverse observations in the frozen window")

        prior = window.comonotonic_pseudocount
        conditional = Fraction(all_adverse + prior, conditioning_hits + prior)
        stress_ticks = ceil(conditional * Fraction(upper) / Fraction(PRECISION))
        stress = max(probabilities[0], Decimal(stress_ticks) * PRECISION)
        return TailStress(window, len(slots), all_adverse, conditioning_hits, upper, stress)
