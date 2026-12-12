from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation, localcontext
from pathlib import Path

from quant._json import fields, json_object, milliseconds, string


@dataclass
class Prediction:
    absolute_error_sum: Decimal = Decimal(0)
    direction_hits: int = 0
    touches: int = 0
    touch_hits: int = 0

    def add(self, predicted: Decimal, mark: Decimal, previous: Decimal, band: tuple[Decimal, Decimal]) -> None:
        touch = predicted in band
        self.absolute_error_sum += abs(predicted - mark)
        self.direction_hits += predicted.compare(previous) == mark.compare(previous)
        self.touches += touch
        self.touch_hits += touch and mark in band


@dataclass
class ArchiveBandCheck:
    checked_rows: int = 0
    matched_rows: int = 0
    lower_mismatches: int = 0
    upper_mismatches: int = 0

    def add(self, computed: tuple[Decimal, Decimal], archived: tuple[Decimal, Decimal]) -> None:
        self.checked_rows += 1
        self.matched_rows += computed == archived
        self.lower_mismatches += computed[0] != archived[0]
        self.upper_mismatches += computed[1] != archived[1]


@dataclass
class AssetCounts:
    rows: int = 0
    missing_override: int = 0
    zero_oracle: int = 0
    band_rows: int = 0
    contained: int = 0
    touches: int = 0
    comparison_rows: int = 0
    observed_touches_on_comparison_rows: int = 0
    archive_band_check: ArchiveBandCheck = field(default_factory=ArchiveBandCheck)
    predictions: dict[str, Prediction] = field(
        default_factory=lambda: {name: Prediction() for name in ("clamped_previous_mark", "oracle", "previous_mark")}
    )


def decimal_input(value: object) -> Decimal:
    text = string(value)
    if len(text) > 64 or re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", text) is None:
        raise ValueError("expected a decimal price or fraction string")
    number = Decimal(text)
    if number < 0 or len(number.as_tuple().digits) > 24 or not -24 <= number.adjusted() <= 18:
        raise ValueError("expected a nonnegative decimal within supported precision and magnitude")
    return number


def archive_band(value: object) -> tuple[Decimal, Decimal]:
    lower, upper = fields(value, "lower", "upper")
    bounds = decimal_input(lower), decimal_input(upper)
    if bounds[0] > bounds[1]:
        raise ValueError("expected archived lower bound at or below upper bound")
    return bounds


def score_archive(data: bytes) -> dict[str, object]:
    start, end, rows = fields(json.loads(data, object_pairs_hook=json_object), "start_ms", "end_ms", "rows")
    start_ms, end_ms = milliseconds(start), milliseconds(end)
    if start_ms >= end_ms or not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty half-open window and a list of archive rows")

    assets: dict[str, AssetCounts] = {}
    previous: dict[str, tuple[int, Decimal]] = {}
    with localcontext(Context(prec=120, rounding=ROUND_HALF_EVEN)):
        for row in rows:
            required = ("time_ms", "asset", "dex", "oraclePx", "markPx", "fundingClamp", "priceDecimals")
            has_archived_band = isinstance(row, dict) and "archivedBand" in row
            names = (*required, "archivedBand") if has_archived_band else required
            time, asset, dex, oracle_px, mark_px, override, decimals, *evidence = fields(row, *names)
            time_ms, name = milliseconds(time), string(asset)
            if dex != "" or not name.isascii() or not name.isalnum():
                raise ValueError("expected a native dex and unqualified asset name")
            if type(decimals) is not int or not 0 <= decimals <= 18:
                raise ValueError("expected priceDecimals as an integer in [0, 18]")
            oracle, mark = decimal_input(oracle_px), decimal_input(mark_px)
            fraction = None if override is None else decimal_input(override)
            archived = archive_band(evidence[0]) if evidence else None
            if archived is not None and (fraction is None or oracle == 0):
                raise ValueError("expected a funding clamp and positive oracle price with archivedBand")
            if mark <= 0:
                raise ValueError("expected a positive mark price")
            prior = previous.get(name)
            if time_ms >= end_ms or (prior is not None and time_ms <= prior[0]):
                raise ValueError("expected strictly increasing per-asset timestamps before end_ms")
            previous[name] = time_ms, mark
            if time_ms < start_ms:
                continue
            if name not in assets:
                assets[name] = AssetCounts()
            counts = assets[name]
            counts.rows += 1
            counts.missing_override += fraction is None
            counts.zero_oracle += oracle == 0
            if fraction is None or oracle == 0:
                continue
            quantum = Decimal(1).scaleb(-decimals)
            lower = ((1 - min(fraction, Decimal("0.9"))) * oracle).quantize(quantum)
            upper = ((1 + fraction) * oracle).quantize(quantum)
            band = lower, upper
            if archived is not None:
                counts.archive_band_check.add(band, archived)
            counts.band_rows += 1
            counts.contained += lower <= mark <= upper
            counts.touches += mark in band
            if prior is None:
                continue
            counts.comparison_rows += 1
            counts.observed_touches_on_comparison_rows += mark in band
            last = prior[1]
            counts.predictions["clamped_previous_mark"].add(max(lower, min(last, upper)), mark, last, band)
            counts.predictions["oracle"].add(oracle, mark, last, band)
            counts.predictions["previous_mark"].add(last, mark, last, band)

    if not assets:
        raise ValueError("expected at least one row inside the scoring window")
    return {
        "archive_sha256": hashlib.sha256(data).hexdigest(),
        "start_ms": start_ms,
        "end_ms": end_ms,
        "reference": "oraclePx proxy",
        "units": "decimal quote price and unitless clamp fraction",
        "rounding": "half-even at priceDecimals",
        "assets": {asset: asdict(counts) for asset, counts in sorted(assets.items())},
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score the native mark-clamp proxy and two baselines on supplied offline rows.",
        epilog=(
            "Supply JSON with start_ms, end_ms (exclusive), and rows ordered by time within each asset. "
            "Each row uses time_ms, asset, dex (empty for native), oraclePx, markPx, fundingClamp, priceDecimals. "
            "Prices are decimal strings in quote units. Funding clamp is a decimal fraction string "
            "(0.125 means 12.5%) or null for a missing override. Earlier rows can seed the previous mark. "
            "All predictions use the same eligible rows and measure direction from the previous mark. "
            "Optional archivedBand contains lower and upper quote-price strings from the original archive. "
            "The report counts exact numerical matches and per-bound mismatches on rows with that evidence. "
            "Use development data here. Sealed data requires the owner-controlled gate."
        ),
    )
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        report = score_archive(args.archive.read_bytes())
    except (OSError, ValueError, InvalidOperation) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
