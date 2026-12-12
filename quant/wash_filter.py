from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Context, Decimal, Inexact, localcontext
from fractions import Fraction
from typing import Literal

from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]

Variant = Literal["filter_off", "filter_on"]
TakerSide = Literal["buy", "sell"]
FlagReason = Literal["self_counterparty", "closed_cluster"]


def _validate_identifier(value: str) -> None:
    if not isinstance(value, str) or not value or any(character.isspace() for character in value):
        raise ValueError("expected a nonempty identifier without whitespace")


def _validate_timestamp(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer timestamp in milliseconds")


def _validate_amount(value: Decimal) -> None:
    if not isinstance(value, Decimal) or not value.is_finite() or not (0 <= value < Decimal("1e18")):
        raise ValueError("expected a nonnegative finite Decimal below 1e18 with up to 18 decimal places")
    exponent = value.as_tuple().exponent
    if not isinstance(exponent, int) or not -18 <= exponent <= 17:
        raise ValueError("expected a nonnegative finite Decimal below 1e18 with up to 18 decimal places")


@dataclass(frozen=True, slots=True)
class Fill:
    fill_id: str
    outcome_id: str
    timestamp_ms: int
    maker: str
    taker: str
    taker_side: TakerSide
    shares: Decimal

    def __post_init__(self) -> None:
        for value in (self.fill_id, self.outcome_id, self.maker, self.taker):
            _validate_identifier(value)
        _validate_timestamp(self.timestamp_ms)
        _validate_amount(self.shares)
        if self.shares == 0:
            raise ValueError("expected positive fill shares")
        if self.taker_side not in ("buy", "sell"):
            raise ValueError("expected taker_side to be buy or sell")
        object.__setattr__(self, "maker", self.maker.lower())
        object.__setattr__(self, "taker", self.taker.lower())

    @property
    def seller(self) -> str:
        return self.maker if self.taker_side == "buy" else self.taker

    @property
    def buyer(self) -> str:
        return self.taker if self.taker_side == "buy" else self.maker


@dataclass(frozen=True, slots=True)
class WashDeclaration:
    outcome_id: str
    start_ms: int
    end_ms: int
    min_cluster_shares: Decimal
    max_net_fraction: Decimal
    variants: tuple[Literal["filter_off"], Literal["filter_on"]] = field(
        init=False, default=("filter_off", "filter_on")
    )

    def __post_init__(self) -> None:
        _validate_identifier(self.outcome_id)
        _validate_timestamp(self.start_ms)
        _validate_timestamp(self.end_ms)
        _validate_amount(self.min_cluster_shares)
        _validate_amount(self.max_net_fraction)
        if self.start_ms >= self.end_ms or self.min_cluster_shares == 0 or self.max_net_fraction >= 1:
            raise ValueError("expected a nonempty window, positive cluster floor, and net fraction below one")


@dataclass(frozen=True, slots=True)
class FillFlag:
    fill_id: str
    reason: FlagReason


@dataclass(frozen=True, slots=True)
class WashTrial:
    variant: Variant
    fills: tuple[Fill, ...]
    volume_shares: Decimal
    signed_taker_shares: Decimal
    maker_volume_shares: tuple[tuple[str, Decimal], ...]
    failure: Literal["empty_window"] | None
    maker_hhi: Fraction | None


@dataclass(frozen=True, slots=True)
class WashReport:
    declaration: WashDeclaration
    trials: tuple[WashTrial, WashTrial]
    flags: tuple[FillFlag, ...]
    label: Literal["wash-like pattern"] = field(init=False, default="wash-like pattern")
    float_fields: tuple[()] = field(init=False, default=())


def _closed_cluster_ids(fills: tuple[Fill, ...], declaration: WashDeclaration) -> set[str]:
    if not fills:
        return set()
    wallets = {
        address: index for index, address in enumerate(sorted({a for fill in fills for a in (fill.maker, fill.taker)}))
    }
    sellers = [wallets[fill.seller] for fill in fills]
    buyers = [wallets[fill.buyer] for fill in fills]
    graph = csr_matrix(([True] * len(fills), (sellers, buyers)), shape=(len(wallets), len(wallets)))
    _, components = connected_components(graph, directed=True, connection="strong")
    labels: list[int] = components.tolist()

    open_components: set[int] = set()
    internal_fills: defaultdict[int, list[str]] = defaultdict(list)
    volume: defaultdict[int, Decimal] = defaultdict(Decimal)
    net = [Decimal(0)] * len(wallets)
    gross = [Decimal(0)] * len(wallets)
    for fill, seller, buyer in zip(fills, sellers, buyers, strict=True):
        source, target = labels[seller], labels[buyer]
        if source != target:
            open_components.update((source, target))
            continue
        internal_fills[source].append(fill.fill_id)
        volume[source] += fill.shares
        net[seller] -= fill.shares
        net[buyer] += fill.shares
        gross[seller] += fill.shares
        gross[buyer] += fill.shares

    unbalanced = {
        label
        for label, change, turnover in zip(labels, net, gross, strict=True)
        if abs(change) > declaration.max_net_fraction * turnover
    }
    return {
        fill_id
        for label, fill_ids in internal_fills.items()
        if label not in open_components and label not in unbalanced and volume[label] >= declaration.min_cluster_shares
        for fill_id in fill_ids
    }


def _trial(variant: Variant, fills: tuple[Fill, ...], *, empty_window: bool) -> WashTrial:
    maker_volume: defaultdict[str, Decimal] = defaultdict(Decimal)
    signed_shares = Decimal(0)
    for fill in fills:
        maker_volume[fill.maker] += fill.shares
        signed_shares += fill.shares if fill.taker_side == "buy" else -fill.shares
    volume_shares = sum(maker_volume.values(), Decimal(0))
    total = Fraction(volume_shares)
    maker_hhi = (
        sum(((Fraction(volume) / total) ** 2 for volume in maker_volume.values()), Fraction()) if total else None
    )
    return WashTrial(
        variant,
        fills,
        volume_shares,
        signed_shares,
        tuple(sorted(maker_volume.items())),
        "empty_window" if empty_window else None,
        maker_hhi,
    )


def evaluate(declaration: WashDeclaration, fills: tuple[Fill, ...]) -> WashReport:
    if not isinstance(fills, tuple) or any(not isinstance(fill, Fill) for fill in fills):
        raise ValueError("expected a tuple of normalized fills")
    if any(
        fill.outcome_id != declaration.outcome_id or not declaration.start_ms <= fill.timestamp_ms < declaration.end_ms
        for fill in fills
    ):
        raise ValueError("expected fills for the declared outcome inside the half-open window")
    if len({fill.fill_id for fill in fills}) != len(fills):
        raise ValueError("expected unique fill IDs")

    self_fills = {fill.fill_id for fill in fills if fill.maker == fill.taker}
    transfers = tuple(fill for fill in fills if fill.fill_id not in self_fills)
    with localcontext(Context(prec=80, traps=[Inexact])):
        cluster_fills = _closed_cluster_ids(transfers, declaration)
        excluded = self_fills | cluster_fills
        retained = tuple(fill for fill in fills if fill.fill_id not in excluded)
        baseline, filtered = declaration.variants
        trials = (_trial(baseline, fills, empty_window=not fills), _trial(filtered, retained, empty_window=not fills))
    flags = tuple(
        FillFlag(fill.fill_id, "self_counterparty" if fill.fill_id in self_fills else "closed_cluster")
        for fill in fills
        if fill.fill_id in excluded
    )
    return WashReport(declaration, trials, flags)
