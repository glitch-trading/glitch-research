from __future__ import annotations


def milliseconds(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer milliseconds")
    return value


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
