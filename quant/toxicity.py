from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from typing import Literal

from quant.order_flow import _validate_positive_decimal, _validate_receipt_ms

Feature = Literal["vpin", "trade_count", "realized_variance"]
FEATURES: tuple[Feature, ...] = ("vpin", "trade_count", "realized_variance")
PERCENTILE = 90

SignSource = Literal["feed_taker", "onchain_taker", "bulk_classification"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Declaration:
    bucket_size: Decimal
    rolling_buckets: int
    trailing_windows: int
    window_ms: int
    evaluation_start_ms: int
    sign_source: SignSource
    price_source: Literal["reference", "proxy"]

    def __post_init__(self) -> None:
        _validate_positive_decimal(self.bucket_size, "bucket size")
        _validate_receipt_ms(self.evaluation_start_ms)
        for setting in (self.rolling_buckets, self.trailing_windows, self.window_ms):
            if type(setting) is not int or setting <= 0:
                raise ValueError("expected positive integer bucket count, threshold history and window duration")
        if self.sign_source not in ("feed_taker", "onchain_taker", "bulk_classification"):
            raise ValueError("expected feed_taker, onchain_taker or bulk_classification sign provenance")
        if self.price_source not in ("reference", "proxy"):
            raise ValueError("expected reference or proxy price provenance")


@dataclass(frozen=True, slots=True)
class Trade:
    received_ms: int
    size: Decimal
    buy_fraction: Decimal

    def __post_init__(self) -> None:
        _validate_receipt_ms(self.received_ms)
        _validate_positive_decimal(self.size, "trade size")
        if (
            not isinstance(self.buy_fraction, Decimal)
            or not self.buy_fraction.is_finite()
            or not 0 <= self.buy_fraction <= 1
        ):
            raise ValueError("expected a finite Decimal buy fraction between zero and one")


@dataclass(frozen=True, slots=True)
class Window:
    start_ms: int
    trades: tuple[Trade, ...]
    prices: tuple[Decimal, ...]
    markout_side: Literal[-1, 1]

    def __post_init__(self) -> None:
        _validate_receipt_ms(self.start_ms)
        if len(self.prices) < 2:
            raise ValueError("expected opening and closing prices")
        if type(self.markout_side) is not int or self.markout_side not in (-1, 1):
            raise ValueError("expected an independently supplied markout side of -1 or 1")
        for price in self.prices:
            _validate_positive_decimal(price, "reference price")


@dataclass(frozen=True, slots=True)
class Provenance:
    source: SignSource
    classification: Literal["exact", "inferred"]


@dataclass(frozen=True, slots=True)
class Trial:
    feature: Feature
    unfiltered_count: int
    skipped_count: int
    unfiltered_mean: Fraction | None
    kept_mean: Fraction | None
    skipped_mean: Fraction | None
    status: Literal["insufficient_data", "single_group", "measured"]


@dataclass(frozen=True, slots=True)
class ResearchReport:
    declaration: Declaration
    absolute_return: tuple[Trial, ...]
    signed_markout: tuple[Trial, ...]
    percentile: int = field(default=PERCENTILE, init=False)
    sample: Literal["exploratory"] = field(default="exploratory", init=False)
    float_fields: tuple[()] = field(default=(), init=False)
    provenance: Provenance = field(init=False)

    def __post_init__(self) -> None:
        for trials in (self.absolute_return, self.signed_markout):
            if tuple(trial.feature for trial in trials) != FEATURES:
                raise ValueError("expected VPIN, trade count and realized variance trials in each target")

        source = self.declaration.sign_source
        object.__setattr__(
            self, "provenance", Provenance(source, "inferred" if source == "bulk_classification" else "exact")
        )


def bucket_scores(declaration: Declaration, trades: Iterable[Trade]) -> Iterator[tuple[int, Fraction]]:
    capacity = Fraction(declaration.bucket_size)
    filled = signed = rolling_sum = Fraction()
    imbalances: deque[Fraction] = deque()
    previous_ms = -1
    for trade in trades:
        if trade.received_ms < previous_ms:
            raise ValueError("expected trades in recorded receipt order")
        if declaration.sign_source != "bulk_classification" and trade.buy_fraction not in (0, 1):
            raise ValueError("expected a zero or one buy fraction for exact taker signs")
        previous_ms = trade.received_ms
        remaining = Fraction(trade.size)
        direction = 2 * Fraction(trade.buy_fraction) - 1
        while remaining:
            piece = min(remaining, capacity - filled)
            filled += piece
            signed += direction * piece
            remaining -= piece
            if filled == capacity:
                imbalance = abs(signed)
                imbalances.append(imbalance)
                rolling_sum += imbalance
                filled = signed = Fraction()
                if len(imbalances) == declaration.rolling_buckets:
                    yield previous_ms, rolling_sum / (declaration.rolling_buckets * capacity)
                    rolling_sum -= imbalances.popleft()


def _validate_windows(declaration: Declaration, windows: tuple[Window, ...]) -> None:
    for window in windows:
        end_ms = window.start_ms + declaration.window_ms
        if any(not window.start_ms <= trade.received_ms < end_ms for trade in window.trades):
            raise ValueError("expected receipts within their half-open clock window")
    for previous, current in zip(windows, windows[1:]):
        if current.start_ms != previous.start_ms + declaration.window_ms:
            raise ValueError("expected contiguous, ordered clock windows")
        if previous.prices[-1] != current.prices[0]:
            raise ValueError("expected adjacent windows to share the boundary price")


def _trial(feature: Feature, kept: list[Fraction], skipped: list[Fraction]) -> Trial:
    count = len(kept) + len(skipped)
    kept_sum = sum(kept, Fraction())
    skipped_sum = sum(skipped, Fraction())
    status: Literal["insufficient_data", "single_group", "measured"] = "insufficient_data"
    if count:
        status = "measured" if kept and skipped else "single_group"
    return Trial(
        feature,
        count,
        len(skipped),
        (kept_sum + skipped_sum) / count if count else None,
        kept_sum / len(kept) if kept else None,
        skipped_sum / len(skipped) if skipped else None,
        status,
    )


def evaluate(declaration: Declaration, windows: Iterable[Window]) -> ResearchReport:
    rows = tuple(windows)
    _validate_windows(declaration, rows)
    updates = bucket_scores(declaration, (trade for row in rows for trade in row.trades))
    pending = next(updates, None)
    vpin: Fraction | None = None
    histories = [deque[Fraction](maxlen=declaration.trailing_windows) for _ in FEATURES]
    abs_kept: list[list[Fraction]] = [[] for _ in FEATURES]
    abs_skipped: list[list[Fraction]] = [[] for _ in FEATURES]
    markout_kept: list[list[Fraction]] = [[] for _ in FEATURES]
    markout_skipped: list[list[Fraction]] = [[] for _ in FEATURES]
    percentile_index = (PERCENTILE * declaration.trailing_windows + 99) // 100 - 1
    for index, row in enumerate(rows):
        end_ms = row.start_ms + declaration.window_ms
        while pending is not None and pending[0] < end_ms:
            _, vpin = pending
            pending = next(updates, None)
        if vpin is None:
            continue
        prices = tuple(map(Fraction, row.prices))
        variance = sum(((right / left - 1) ** 2 for left, right in zip(prices, prices[1:])), Fraction())
        scores = (vpin, Fraction(len(row.trades)), variance)
        if index + 1 < len(rows) and row.start_ms >= declaration.evaluation_start_ms:
            following = rows[index + 1]
            next_return = Fraction(following.prices[-1]) / Fraction(following.prices[0]) - 1
            for offset, (history, score) in enumerate(zip(histories, scores, strict=True)):
                if len(history) == declaration.trailing_windows:
                    skip = score > sorted(history)[percentile_index]
                    (abs_skipped if skip else abs_kept)[offset].append(abs(next_return))
                    (markout_skipped if skip else markout_kept)[offset].append(next_return * row.markout_side)
        for history, score in zip(histories, scores, strict=True):
            history.append(score)
    return ResearchReport(
        declaration,
        tuple(_trial(*items) for items in zip(FEATURES, abs_kept, abs_skipped, strict=True)),
        tuple(_trial(*items) for items in zip(FEATURES, markout_kept, markout_skipped, strict=True)),
    )
