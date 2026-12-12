from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from quant._json import fields, json_object, milliseconds, string


@dataclass(frozen=True)
class Window:
    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if self.start_ms >= self.end_ms:
            raise ValueError("expected a nonempty half-open interval")


@dataclass(frozen=True)
class Record:
    window: Window
    source: str


def _text(value: object) -> str:
    result = string(value).strip()
    if not result:
        raise ValueError("expected nonempty text")
    return result


def _record(value: object) -> Record:
    start, end, source = fields(value, "start_ms", "end_ms", "source")
    return Record(Window(milliseconds(start), milliseconds(end)), _text(source))


def _gaps(window: Window, records: object) -> list[Window]:
    if not isinstance(records, list):
        raise ValueError("expected a list of dated evidence records")
    ordered = sorted((_record(record) for record in records), key=lambda record: record.window.start_ms)
    previous_end = 0
    cursor = window.start_ms
    gaps: list[Window] = []
    for record in ordered:
        start, end = record.window.start_ms, record.window.end_ms
        if start < previous_end:
            raise ValueError("expected non-overlapping evidence records within each series")
        previous_end = end
        start = min(start, window.end_ms)
        if cursor < start:
            gaps.append(Window(cursor, start))
        cursor = min(max(cursor, end), window.end_ms)
    if cursor < window.end_ms:
        gaps.append(Window(cursor, window.end_ms))
    return gaps


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check supplied HIP-3 fee evidence intervals for a single market.",
        epilog=(
            "The manifest's window uses start_ms and end_ms (UTC epoch milliseconds, end exclusive). "
            "Provide tier, referral and builder under assumptions. Under evidence, provide separate lists "
            "for growth_mode, deployer_fee and protocol_fee, with start_ms, end_ms and a source locator in each record. "
            "Use an empty list for a missing series. Review the sources before relying on any interval. "
            "Exit codes: 0 for supplied coverage, 1 for gaps, 2 for invalid input."
        ),
    )
    parser.add_argument("manifest", type=Path, help="JSON manifest with market, window, assumptions and evidence")
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"), object_pairs_hook=json_object)
        market, window, assumptions, evidence = fields(manifest, "market", "window", "assumptions", "evidence")
        market = _text(market)
        start, end = fields(window, "start_ms", "end_ms")
        window = Window(milliseconds(start), milliseconds(end))
        tier, referral, builder = fields(assumptions, "tier", "referral", "builder")
        growth, deployer, protocol = fields(evidence, "growth_mode", "deployer_fee", "protocol_fee")
        gaps = {
            "growth_mode": _gaps(window, growth),
            "deployer_fee": _gaps(window, deployer),
            "protocol_fee": _gaps(window, protocol),
        }
        report = {
            "market": market,
            "window": asdict(window),
            "assumptions": {"tier": _text(tier), "referral": _text(referral), "builder": _text(builder)},
            "status": "incomplete" if any(gaps.values()) else "supplied_intervals_cover_window",
            "source_review": "required",
            "gaps": {series: [asdict(gap) for gap in windows] for series, windows in gaps.items()},
        }
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    return 1 if any(gaps.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
