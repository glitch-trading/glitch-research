from __future__ import annotations

import json
import os
import tempfile
from decimal import Decimal
from fractions import Fraction
from math import isfinite
from pathlib import Path


def milliseconds(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer milliseconds")
    return value


def exact_decimal(value: float) -> Decimal:
    if not isfinite(value):
        raise ArithmeticError("expected a finite binary64 value")
    encoded = Decimal.from_float(value)
    if float(encoded) != value:
        raise ArithmeticError("expected an exact binary64 round trip")
    return encoded


def fields(value: object, *names: str) -> tuple[object, ...]:
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"expected exactly these JSON fields: {', '.join(names)}")
    fields: tuple[object, ...] = tuple(value[name] for name in names)
    return fields


def string(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("expected a JSON string")
    return value


def json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("expected unique JSON object fields")
    return result


def nonempty_text(value: object) -> str:
    result = string(value).strip()
    if not result:
        raise ValueError("expected nonempty text")
    return result


def _exact_number(value: object) -> str:
    if isinstance(value, (Decimal, Fraction)):
        return str(value)
    raise TypeError("expected a Decimal or Fraction for exact JSON encoding")


def json_line(value: object) -> bytes:
    return (
        json.dumps(value, default=_exact_number, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def publish(path: Path, payload: object) -> None:
    # keep: a per-call pending name lets a crash before the link leave an inert orphan instead of wedging the path
    descriptor, pending = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".pending")
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(json_line(payload))
            file.flush()
            os.fsync(file.fileno())
        os.link(pending, path)  # keep: unlike rename, link refuses to replace an existing record
    finally:
        os.unlink(pending)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
