from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Literal
from uuid import UUID

type Outcome = Literal["up", "down"]
type Reason = Literal[
    "missing_cost", "missing_inventory_history", "unsupported_inventory_movements", "unresolved", "mixed_outcomes"
]


@dataclass(frozen=True, slots=True)
class Fill:
    fill_id: str
    outcome: Outcome
    price: Decimal | None
    shares: Decimal
    fee: Decimal | None


@dataclass(frozen=True, slots=True)
class Episode:
    wallet_id: UUID
    condition_id: str
    asset: Literal["BTC", "ETH", "SOL"]
    duration: Literal["5m", "15m", "1h", "4h"]
    inventory_history: Literal["purchase_only", "missing", "other_movements"]
    winning_outcome: Outcome | None
    fills: tuple[Fill, ...]


@dataclass(frozen=True, slots=True)
class ScoredEpisode:
    wallet_id: UUID
    condition_id: str
    entry_price: Fraction
    fee_per_share: Fraction
    edge: Fraction
    status: Literal["scored"] = field(init=False, default="scored")


@dataclass(frozen=True, slots=True)
class UnavailableEpisode:
    wallet_id: UUID
    condition_id: str
    reasons: tuple[Reason, ...]
    status: Literal["unavailable"] = field(init=False, default="unavailable")


def _finite_decimal(value: Decimal) -> bool:
    return isinstance(value, Decimal) and value.is_finite()


def score_episode(episode: Episode) -> ScoredEpisode | UnavailableEpisode:
    if not isinstance(episode.wallet_id, UUID) or episode.wallet_id.version != 4:
        raise ValueError("Expected an opaque version 4 UUID for wallet_id")
    if not isinstance(episode.condition_id, str) or not episode.condition_id.strip():
        raise ValueError("Expected a nonempty condition_id")
    if episode.asset not in ("BTC", "ETH", "SOL") or episode.duration not in ("5m", "15m", "1h", "4h"):
        raise ValueError("Expected BTC, ETH or SOL and a duration of 5m, 15m, 1h or 4h")
    if episode.inventory_history not in ("purchase_only", "missing", "other_movements"):
        raise ValueError("Expected purchase_only, missing or other_movements inventory history")
    if episode.winning_outcome not in ("up", "down", None):
        raise ValueError("Expected an up, down or unresolved outcome")
    if not isinstance(episode.fills, tuple) or not episode.fills:
        raise ValueError("Expected a nonempty tuple of purchase fills")

    fill_ids: set[str] = set()
    outcomes: set[Outcome] = set()
    shares = Fraction()
    entry_cost = Fraction()
    fees = Fraction()
    missing_cost = False
    for fill in episode.fills:
        if not isinstance(fill, Fill) or not isinstance(fill.fill_id, str) or not fill.fill_id.strip():
            raise ValueError("Expected a Fill with a nonempty fill_id")
        if fill.fill_id in fill_ids:
            raise ValueError("Expected unique fill IDs within an episode")
        if fill.outcome not in ("up", "down"):
            raise ValueError("Expected an up or down purchase")
        if not _finite_decimal(fill.shares) or fill.shares <= 0:
            raise ValueError("Expected a finite positive Decimal share size")
        if fill.price is not None and (not _finite_decimal(fill.price) or not 0 <= fill.price <= 1):
            raise ValueError("Expected a finite Decimal price between zero and one")
        if fill.fee is not None and (not _finite_decimal(fill.fee) or fill.fee < 0):
            raise ValueError("Expected a finite nonnegative Decimal fee amount")
        fill_ids.add(fill.fill_id)
        outcomes.add(fill.outcome)
        if fill.price is None or fill.fee is None:
            missing_cost = True
            continue
        fill_shares = Fraction(fill.shares)
        shares += fill_shares
        entry_cost += fill_shares * Fraction(fill.price)
        fees += Fraction(fill.fee)

    reasons: list[Reason] = []
    if missing_cost:
        reasons.append("missing_cost")
    if episode.inventory_history == "missing":
        reasons.append("missing_inventory_history")
    if episode.inventory_history == "other_movements":
        reasons.append("unsupported_inventory_movements")
    if episode.winning_outcome is None:
        reasons.append("unresolved")
    if len(outcomes) > 1:
        reasons.append("mixed_outcomes")
    if reasons:
        return UnavailableEpisode(episode.wallet_id, episode.condition_id, tuple(reasons))

    entry_price = entry_cost / shares
    fee_per_share = fees / shares
    payout_per_share = int(episode.winning_outcome in outcomes)
    return ScoredEpisode(
        episode.wallet_id,
        episode.condition_id,
        entry_price,
        fee_per_share,
        payout_per_share - entry_price - fee_per_share,
    )
