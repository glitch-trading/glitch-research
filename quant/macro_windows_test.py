from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from quant.macro_windows import WindowConfig, classify_entries, load_calendar


def _event(**overrides: object) -> dict[str, object]:
    return {
        "kind": "CPI",
        "release_at": "2026-01-15T13:30:00Z",
        "source_url": "https://example.net/schedule",
        "retrieved_on": "2026-01-01",
        "source_sha256": "a" * 64,
        **overrides,
    }


def _calendar(path: Path, *events: dict[str, object]) -> Path:
    path.write_text(json.dumps({"events": events}), encoding="utf-8")
    return path


@pytest.mark.parametrize("field", ["source_url", "retrieved_on", "source_sha256"])
def test_calendar_requires_each_provenance_field(tmp_path: Path, field: str) -> None:
    event = _event()
    del event[field]
    with pytest.raises(ValueError):
        load_calendar(_calendar(tmp_path / "calendar.json", event))


@pytest.mark.parametrize(
    "overrides",
    [
        {"unexpected": True},
        {"kind": "OTHER"},
        {"source_url": "file:///schedule"},
        {"retrieved_on": "20260101"},
        {"source_sha256": "a" * 63},
        {"release_at": "2026-01-15T13:30:00"},
    ],
)
def test_calendar_rejects_bad_event_fields(tmp_path: Path, overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        load_calendar(_calendar(tmp_path / "calendar.json", _event(**overrides)))


@pytest.mark.parametrize(
    "payload",
    ['{"events":[],"extra":true}', '{"events":[],"events":[]}', '{"events":[]}', '{"events":{}}'],
)
def test_calendar_rejects_bad_envelopes(tmp_path: Path, payload: str) -> None:
    path = tmp_path / "calendar.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        load_calendar(path)


def test_calendar_rejects_duplicate_release_across_offsets(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_calendar(_calendar(tmp_path / "calendar.json", _event(), _event(release_at="2026-01-15T08:30:00-05:00")))


@pytest.mark.parametrize("minutes", [-1, True, 10**20])
def test_config_rejects_invalid_minutes(minutes: int) -> None:
    with pytest.raises(ValueError):
        WindowConfig(minutes, 5)


def test_classification_rejects_naive_entry_time(tmp_path: Path) -> None:
    calendar = load_calendar(_calendar(tmp_path / "calendar.json", _event()))
    with pytest.raises(ValueError):
        classify_entries(calendar, WindowConfig(2, 5), (datetime(2026, 1, 15, 13, 30),))


def test_inclusive_windows_account_for_every_entry_once(tmp_path: Path) -> None:
    calendar = load_calendar(
        _calendar(
            tmp_path / "calendar.json",
            _event(kind="NFP", release_at="2026-01-15T15:31:00+02:00"),
            _event(),
        )
    )
    timestamps = tuple(
        datetime.fromisoformat(f"2026-01-15T{time}Z")
        for time in ("13:36:00.000001", "13:28:00", "13:27:59.999999", "13:29:00", "13:36:00", "13:29:00")
    )
    decisions = classify_entries(calendar, WindowConfig(2, 5), timestamps)
    assert tuple(decision.entry_at for decision in decisions) == timestamps
    assert tuple(tuple(event.kind for event in decision.events) for decision in decisions) == (
        (),
        ("CPI",),
        (),
        ("CPI", "NFP"),
        ("NFP",),
        ("CPI", "NFP"),
    )
