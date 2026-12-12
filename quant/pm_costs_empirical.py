from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from fractions import Fraction
from typing import Literal


@dataclass(frozen=True)
class Quote:
    token: str
    time_ms: int
    bid: Decimal
    ask: Decimal
    tick_size: Decimal


@dataclass(frozen=True)
class SignedFill:
    fill_id: str
    market: str
    token: str
    asset: Literal["BTC", "ETH", "SOL"]
    expiry_ms: int
    time_ms: int
    side: Literal["buy", "sell"]
    price: Decimal
    shares: Decimal
    maker_address: str


@dataclass(frozen=True)
class Fill(SignedFill):
    prior: Quote
    lagged: Quote


@dataclass(frozen=True)
class Declaration:
    lag_ms: int
    max_quote_age_ms: int
    price_edges: tuple[Decimal, ...]
    expiry_edges_ms: tuple[int, ...]


TICK_SIZES = frozenset(map(Decimal, ("0.1", "0.01", "0.005", "0.0025", "0.001", "0.0001")))
DAY_MS = 86_400_000


@dataclass(frozen=True, order=True)
class Regime:
    tick_size: Decimal
    spread_ticks: int
    price_zone: Literal["lower_tail", "interior", "upper_tail"]


@dataclass(frozen=True, order=True)
class SpreadGroup:
    asset: str
    price_bucket: int
    expiry_bucket: int
    regime: Regime


@dataclass(frozen=True)
class SpreadMeans:
    effective_half_spread: Fraction
    realized_half_spread: Fraction
    lagged_midpoint_impact: Fraction


@dataclass(frozen=True)
class SpreadRow:
    key: SpreadGroup
    fill_count: int
    shares: Decimal
    equal_fill: SpreadMeans
    share_volume: SpreadMeans


@dataclass(frozen=True)
class MakerConcentration:
    market: str
    utc_day: int
    address_hhi: Fraction
    fill_count: int


@dataclass(frozen=True)
class Report:
    declaration: Declaration
    spreads: tuple[SpreadRow, ...]
    maker_concentration: tuple[MakerConcentration, ...]


def _probability(value: Decimal) -> bool:
    return (
        isinstance(value, Decimal)
        and value.is_finite()
        and 0 < value < 1
        and value.as_tuple().exponent in range(-12, 1)
    )


def _mid(quote: Quote) -> Fraction:
    return (Fraction(quote.bid) + Fraction(quote.ask)) / 2


def classify(quote: Quote) -> Regime:
    tick = quote.tick_size
    if not isinstance(tick, Decimal) or not tick.is_finite() or tick not in TICK_SIZES:
        raise ValueError(f"expected a tick size from {sorted(TICK_SIZES)}")
    if not _probability(quote.bid) or not _probability(quote.ask) or quote.bid >= quote.ask:
        raise ValueError("expected an uncrossed two-sided interior quote")
    bid_ticks = Fraction(quote.bid) / Fraction(tick)
    ask_ticks = Fraction(quote.ask) / Fraction(tick)
    if bid_ticks.denominator != 1 or ask_ticks.denominator != 1:
        raise ValueError("expected both quotes on the observed tick grid")
    midpoint = _mid(quote)
    zone: Literal["lower_tail", "interior", "upper_tail"] = "interior"
    if midpoint < Fraction(1, 25):
        zone = "lower_tail"
    elif midpoint > Fraction(24, 25):
        zone = "upper_tail"
    return Regime(tick, int(ask_ticks - bid_ticks), zone)


def _positive_int(value: int) -> bool:
    return type(value) is int and value > 0


def _validate_declaration(declaration: Declaration) -> None:
    if not _positive_int(declaration.lag_ms) or not _positive_int(declaration.max_quote_age_ms):
        raise ValueError("expected positive integer lag and maximum quote age in milliseconds")
    prices, expiries = declaration.price_edges, declaration.expiry_edges_ms
    if (
        not isinstance(prices, tuple)
        or not all(_probability(edge) for edge in prices)
        or any(low >= high for low, high in zip(prices, prices[1:]))
    ):
        raise ValueError("expected strictly increasing interior Decimal price edges")
    if (
        not isinstance(expiries, tuple)
        or not all(_positive_int(edge) for edge in expiries)
        or any(low >= high for low, high in zip(expiries, expiries[1:]))
    ):
        raise ValueError("expected strictly increasing positive integer expiry edges")


def _validate_fill(fill: Fill, declaration: Declaration) -> None:
    if not all(
        isinstance(value, str) and value and value == value.strip()
        for value in (fill.fill_id, fill.market, fill.token, fill.maker_address)
    ):
        raise ValueError("expected nonempty fill, market, token and maker identifiers")
    if fill.side not in ("buy", "sell") or fill.asset not in ("BTC", "ETH", "SOL"):
        raise ValueError("expected a signed buy or sell for BTC, ETH or SOL")
    if not _probability(fill.price) or not (
        isinstance(fill.shares, Decimal)
        and fill.shares.is_finite()
        and 0 < fill.shares <= 10**12
        and fill.shares.as_tuple().exponent in range(-12, 13)
    ):
        raise ValueError("expected an interior price and positive finite shares within archive precision bounds")
    if fill.prior.token != fill.token or fill.lagged.token != fill.token:
        raise ValueError("expected quotes for the taker token")
    times = (fill.prior.time_ms, fill.time_ms, fill.lagged.time_ms, fill.expiry_ms)
    if any(type(time) is not int or time < 0 for time in times):
        raise ValueError("expected nonnegative integer receipt times and expiry in milliseconds")
    horizon = fill.time_ms + declaration.lag_ms
    if not fill.prior.time_ms < fill.time_ms < fill.lagged.time_ms < horizon < fill.expiry_ms:
        raise ValueError("expected prior quote, fill, lagged quote, horizon and expiry in that order")
    if max(fill.time_ms - fill.prior.time_ms, horizon - fill.lagged.time_ms) > declaration.max_quote_age_ms:
        raise ValueError("expected fresh quotes at the fill and horizon")


def _means(effective: Fraction, realized: Fraction, weight: Fraction) -> SpreadMeans:
    return SpreadMeans(effective / weight, realized / weight, (effective - realized) / weight)


def _spread_row(key: SpreadGroup, rows: list[tuple[Decimal, Fraction, Fraction]]) -> SpreadRow:
    effective = sum((row[1] for row in rows), Fraction())
    realized = sum((row[2] for row in rows), Fraction())
    with localcontext(Context(prec=50)):
        shares = sum((row[0] for row in rows), Decimal(0))
    weighted_effective = sum((Fraction(size) * eff for size, eff, _ in rows), Fraction())
    weighted_realized = sum((Fraction(size) * real for size, _, real in rows), Fraction())
    return SpreadRow(
        key,
        len(rows),
        shares,
        _means(effective, realized, Fraction(len(rows))),
        _means(weighted_effective, weighted_realized, Fraction(shares)),
    )


def summarize(fills: tuple[Fill, ...], declaration: Declaration) -> Report:
    _validate_declaration(declaration)
    if not fills:
        raise ValueError("expected at least one signed fill with paired quotes")
    groups: defaultdict[SpreadGroup, list[tuple[Decimal, Fraction, Fraction]]] = defaultdict(list)
    maker_shares: defaultdict[tuple[str, int], dict[str, Fraction]] = defaultdict(dict)
    maker_counts: Counter[tuple[str, int]] = Counter()
    seen: set[str] = set()
    for fill in fills:
        _validate_fill(fill, declaration)
        if fill.fill_id in seen:
            raise ValueError("expected unique ledger fill IDs")
        seen.add(fill.fill_id)
        regime = classify(fill.prior)
        classify(fill.lagged)
        pre_mid = _mid(fill.prior)
        post_mid = _mid(fill.lagged)
        price = Fraction(fill.price)
        sign = 1 if fill.side == "buy" else -1
        key = SpreadGroup(
            fill.asset,
            bisect_right(declaration.price_edges, pre_mid),
            bisect_right(declaration.expiry_edges_ms, fill.expiry_ms - fill.time_ms),
            regime,
        )
        groups[key].append((fill.shares, sign * (price - pre_mid), sign * (price - post_mid)))
        market_day = (fill.market, fill.time_ms // DAY_MS)
        addresses = maker_shares[market_day]
        maker = fill.maker_address.lower()
        addresses[maker] = addresses.get(maker, Fraction()) + Fraction(fill.shares)
        maker_counts[market_day] += 1
    concentration = []
    for (market, day), addresses in sorted(maker_shares.items()):
        total = sum(addresses.values(), Fraction())
        hhi = sum(((volume / total) ** 2 for volume in addresses.values()), Fraction())
        concentration.append(MakerConcentration(market, day, hhi, maker_counts[(market, day)]))
    return Report(
        declaration,
        tuple(_spread_row(key, rows) for key, rows in sorted(groups.items())),
        tuple(concentration),
    )


def _quote_before(times: list[int], timeline: dict[int, Quote | None], cutoff: int) -> Quote:
    index = bisect_left(times, cutoff)
    if index == 0:
        raise ValueError("expected an archived quote strictly before the cutoff")
    quote = timeline[times[index - 1]]
    if quote is None:
        raise ValueError("expected a single archived quote at the selected receipt time")
    return quote


def summarize_archived(fills: tuple[SignedFill, ...], quotes: tuple[Quote, ...], declaration: Declaration) -> Report:
    _validate_declaration(declaration)
    by_token: defaultdict[str, dict[int, Quote | None]] = defaultdict(dict)
    for quote in quotes:
        if type(quote.time_ms) is not int or quote.time_ms < 0:
            raise ValueError("expected nonnegative integer quote receipt times in milliseconds")
        timeline = by_token[quote.token]
        timeline[quote.time_ms] = None if quote.time_ms in timeline else quote
    times_by_token = {token: sorted(timeline) for token, timeline in by_token.items()}

    paired = []
    for fill in fills:
        if type(fill.time_ms) is not int or fill.time_ms < 0:
            raise ValueError("expected nonnegative integer fill receipt times in milliseconds")
        if fill.token not in times_by_token:
            raise ValueError("expected archived quotes for the taker token")
        times = times_by_token[fill.token]
        timeline = by_token[fill.token]
        prior = _quote_before(times, timeline, fill.time_ms)
        lagged = _quote_before(times, timeline, fill.time_ms + declaration.lag_ms)
        paired.append(
            Fill(
                fill.fill_id,
                fill.market,
                fill.token,
                fill.asset,
                fill.expiry_ms,
                fill.time_ms,
                fill.side,
                fill.price,
                fill.shares,
                fill.maker_address,
                prior,
                lagged,
            )
        )
    return summarize(tuple(paired), declaration)
