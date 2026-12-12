from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, Context, Decimal, localcontext
from fractions import Fraction
from math import ceil
from typing import Literal

Source = Literal["hyperliquid_mechanism", "polymarket"]


@dataclass(frozen=True)
class Level:
    price: Decimal
    shares: Decimal


@dataclass(frozen=True)
class Book:
    source: Source
    token: str
    time_ms: int
    midpoint: Decimal
    asks: tuple[Level, ...]


@dataclass(frozen=True)
class ImpactDeclaration:
    source: Source
    provenance: Literal["synthetic", "exploratory"]
    sizes: tuple[Decimal, ...]
    quantile: Decimal
    max_slippage: Decimal
    max_logit_move: Decimal
    min_gap_s: int
    recovery_multiple: Decimal
    rho_per_s: Decimal


@dataclass(frozen=True)
class Trial:
    size: Decimal
    unfilled: int
    slippage: Decimal | None


@dataclass(frozen=True)
class ImpactReport:
    declaration: ImpactDeclaration
    token: str
    replay_times_ms: tuple[int, ...]
    current_time_ms: int
    trials: tuple[Trial, ...]
    b_eff: Decimal
    liquidity_cap: Decimal
    slippage_cap: Decimal
    clip_cap: Decimal
    gap_s: int


def _positive(value: Decimal) -> bool:
    return (
        isinstance(value, Decimal)
        and value.is_finite()
        and 0 < value <= 10**12
        and value.as_tuple().exponent in range(-40, 13)
    )


def _validate_declaration(declaration: ImpactDeclaration) -> None:
    if declaration.source not in ("hyperliquid_mechanism", "polymarket"):
        raise ValueError("expected an approved data source")
    if declaration.provenance not in ("synthetic", "exploratory"):
        raise ValueError("expected synthetic or exploratory replay provenance")
    sizes = declaration.sizes
    if (
        not isinstance(sizes, tuple)
        or not sizes
        or any(not _positive(size) or size > 5 for size in sizes)
        or any(left >= right for left, right in zip(sizes, sizes[1:]))
    ):
        raise ValueError("expected increasing Decimal clip sizes up to five shares")
    if not _positive(declaration.quantile) or declaration.quantile > 1:
        raise ValueError("expected Decimal quantile in (0, 1]")
    if not _positive(declaration.max_slippage) or declaration.max_slippage >= 1:
        raise ValueError("expected absolute Decimal price slippage in (0, 1)")
    if not _positive(declaration.max_logit_move):
        raise ValueError("expected a positive Decimal logit budget")
    if type(declaration.min_gap_s) is not int or declaration.min_gap_s < 60:
        raise ValueError("expected an integer tranche gap of at least 60 seconds")
    if not _positive(declaration.recovery_multiple) or not _positive(declaration.rho_per_s):
        raise ValueError("expected positive Decimal recovery multiple and rate per second")


def _validate_book(book: Book, current: Book, source: Source) -> None:
    if (
        book.source != source
        or not isinstance(book.token, str)
        or not book.token.strip()
        or book.token != current.token
    ):
        raise ValueError("expected snapshots for the declared source and one token")
    if type(book.time_ms) is not int or book.time_ms < 0:
        raise ValueError("expected nonnegative integer receipt times")
    if not _positive(book.midpoint) or book.midpoint >= 1:
        raise ValueError("expected an interior Decimal midpoint")
    last_price = book.midpoint
    for level in book.asks:
        if not _positive(level.price) or not last_price < level.price < 1:
            raise ValueError("expected increasing interior Decimal asks above midpoint")
        if not _positive(level.shares):
            raise ValueError("expected positive Decimal shares per level")
        last_price = level.price


def _replay(book: Book, size: Fraction) -> Fraction | None:
    remaining = size
    cost = Fraction()
    for level in book.asks:
        take = min(remaining, Fraction(level.shares))
        cost += take * Fraction(level.price)
        remaining -= take
        if not remaining:
            return cost / size - Fraction(book.midpoint)
    return None


def _liquidity(book: Book) -> tuple[Decimal, Decimal]:
    with localcontext(Context(prec=90)):
        first = book.asks[0].price
        first_logit = first.ln() - (1 - first).ln()
        shares = Decimal(0)
        cross_product = Decimal(0)
        squared_logit_moves = Decimal(0)
        for level in book.asks[1:]:
            shares += level.shares
            logit_move = level.price.ln() - (1 - level.price).ln() - first_logit
            cross_product += logit_move * shares
            squared_logit_moves += logit_move**2
        return cross_product / squared_logit_moves, shares + book.asks[0].shares


def evaluate(history: tuple[Book, ...], current: Book, declaration: ImpactDeclaration) -> ImpactReport:
    _validate_declaration(declaration)
    _validate_book(current, current, declaration.source)
    if len(current.asks) < 2:
        raise ValueError("expected at least two current ask levels for a liquidity fit")
    if not isinstance(history, tuple) or not history:
        raise ValueError("expected a nonempty tuple of earlier replay snapshots")
    previous = -1
    for book in history:
        _validate_book(book, current, declaration.source)
        if not previous < book.time_ms < current.time_ms:
            raise ValueError("expected unique chronological snapshots strictly before the current book")
        previous = book.time_ms

    b_eff, current_depth = _liquidity(current)
    liquidity_limit = min(Fraction(current_depth), Fraction(b_eff) * Fraction(declaration.max_logit_move))
    rank = ceil(Fraction(declaration.quantile) * len(history))
    slippage_cap = Decimal(0)
    liquidity_cap = Decimal(0)
    trials = []
    for size in declaration.sizes:
        shares = Fraction(size)
        samples = sorted(sample for book in history if (sample := _replay(book, shares)) is not None)
        unfilled = len(history) - len(samples)
        slippage = None
        if rank <= len(samples):
            quantile = samples[rank - 1]
            if quantile <= Fraction(declaration.max_slippage):
                slippage_cap = size
            with localcontext(Context(prec=50, rounding=ROUND_CEILING)):
                slippage = Decimal(quantile.numerator) / Decimal(quantile.denominator)
        if shares <= liquidity_limit:
            liquidity_cap = size
        trials.append(Trial(size, unfilled, slippage))
    recovery_gap = ceil(Fraction(declaration.recovery_multiple) / Fraction(declaration.rho_per_s))
    return ImpactReport(
        declaration,
        current.token,
        tuple(book.time_ms for book in history),
        current.time_ms,
        tuple(trials),
        b_eff,
        liquidity_cap,
        slippage_cap,
        min(slippage_cap, liquidity_cap),
        max(declaration.min_gap_s, recovery_gap),
    )
