from __future__ import annotations

import json
import re
from argparse import ArgumentParser
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

_EVENT_KINDS = ("FOMC", "CPI", "NFP")
_ISO_TIMESTAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)
_MAX_MINUTES = timedelta.max // timedelta(minutes=1)


@dataclass(frozen=True)
class WindowConfig:
    before_minutes: int
    after_minutes: int

    def __post_init__(self) -> None:
        for minutes in (self.before_minutes, self.after_minutes):
            if type(minutes) is not int or not 0 <= minutes <= _MAX_MINUTES:
                raise ValueError(f"expected integer window minutes in [0, {_MAX_MINUTES}]")


@dataclass(frozen=True)
class Release:
    kind: str
    release_at: datetime
    source_url: str
    retrieved_on: date
    source_sha256: str


@dataclass(frozen=True)
class Calendar:
    events: tuple[Release, ...]
    sha256: str


@dataclass(frozen=True)
class EntryDecision:
    entry_at: datetime
    events: tuple[Release, ...]

    @property
    def eligible(self) -> bool:
        return not self.events


def _json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("expected unique JSON object fields")
    return result


def _fields(value: object, *names: str) -> tuple[object, ...]:
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"expected exactly these JSON fields: {', '.join(names)}")
    fields: tuple[object, ...] = tuple(value[name] for name in names)
    return fields


def _utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("expected a timezone-aware timestamp")
    try:
        return value.astimezone(UTC)
    except OverflowError as error:
        raise ValueError("timestamp is outside the UTC datetime range") from error


def _timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not _ISO_TIMESTAMP.fullmatch(value):
        raise ValueError("expected an ISO 8601 timestamp with seconds and a UTC offset")
    return _utc(datetime.fromisoformat(value))


def _release(value: object) -> Release:
    kind, release_at, source_url, retrieved_on, source_hash = _fields(
        value, "kind", "release_at", "source_url", "retrieved_on", "source_sha256"
    )
    if not isinstance(kind, str) or kind not in _EVENT_KINDS:
        raise ValueError("expected release kind FOMC, CPI, or NFP")
    if not isinstance(source_url, str) or re.search(r"[\s\x00-\x1f\x7f\\]", source_url):
        raise ValueError("expected an HTTPS schedule source URL")
    source = urlsplit(source_url)
    if source.scheme != "https" or not source.hostname or source.username is not None or source.port == 0:
        raise ValueError("expected an HTTPS schedule source URL without user info")
    if not isinstance(retrieved_on, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", retrieved_on):
        raise ValueError("expected a retrieval date in YYYY-MM-DD format")
    if not isinstance(source_hash, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", source_hash):
        raise ValueError("expected a 64-digit source SHA-256 hash")
    return Release(kind, _timestamp(release_at), source_url, date.fromisoformat(retrieved_on), source_hash.lower())


def load_calendar(path: Path) -> Calendar:
    payload = path.read_bytes()
    (events,) = _fields(json.loads(payload, object_pairs_hook=_json_object), "events")
    if not isinstance(events, list) or not events:
        raise ValueError("expected a nonempty array of calendar events")
    releases = tuple(sorted(map(_release, events), key=lambda event: (event.release_at, event.kind)))
    if len({(event.release_at, event.kind) for event in releases}) != len(releases):
        raise ValueError("expected unique release times within each release kind")
    return Calendar(releases, sha256(payload).hexdigest())


def classify_entries(
    calendar: Calendar, config: WindowConfig, timestamps: Iterable[datetime]
) -> tuple[EntryDecision, ...]:
    earliest = -timedelta(minutes=config.before_minutes)
    latest = timedelta(minutes=config.after_minutes)
    return tuple(
        EntryDecision(
            entry_at, tuple(event for event in calendar.events if earliest <= entry_at - event.release_at <= latest)
        )
        for entry_at in map(_utc, timestamps)
    )


def main() -> None:
    parser = ArgumentParser(description="Classify entries against a frozen macro-event skip window")
    parser.add_argument("calendar", type=Path, help="JSON file containing an events array with source provenance")
    parser.add_argument("--before-minutes", required=True, type=int)
    parser.add_argument("--after-minutes", required=True, type=int)
    parser.add_argument("entry_at", nargs="+", help="ISO 8601 entry timestamps with a UTC offset")
    args = parser.parse_args()
    try:
        config = WindowConfig(args.before_minutes, args.after_minutes)
        calendar = load_calendar(args.calendar)
        decisions = classify_entries(calendar, config, map(_timestamp, args.entry_at))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    eligible = sum(decision.eligible for decision in decisions)
    report = {
        "config": asdict(config),
        "calendar_sha256": calendar.sha256,
        "eligible": eligible,
        "skipped": len(decisions) - eligible,
        "entries": [{**asdict(decision), "eligible": decision.eligible} for decision in decisions],
    }
    print(json.dumps(report, default=str, allow_nan=False))


if __name__ == "__main__":
    main()
