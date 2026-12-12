from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from quant.bar_day_null import BarDayNullDeclaration, BarRefitNullReport, bar_refit_null
from quant.bar_walk_forward import (
    BarWalkForwardDeclaration,
    BarWalkForwardReport,
    LabelInterval,
    walk_forward_bar_drift,
)


def _exact_number(value: object) -> str:
    if isinstance(value, (Decimal, Fraction)):
        return str(value)
    raise TypeError("expected a Decimal or Fraction for exact JSON encoding")


def _json_line(value: object) -> bytes:
    return (
        json.dumps(value, default=_exact_number, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def _publish(path: Path, payload: object) -> None:
    pending = path.with_suffix(".pending")
    with pending.open("xb") as file:
        file.write(_json_line(payload))
    pending.rename(path)


def _register(
    run: Path,
    model: BarWalkForwardDeclaration,
    rows: tuple[LabelInterval, ...],
    null: BarDayNullDeclaration | None = None,
) -> None:
    inputs = sha256()
    for row in rows:
        inputs.update(_json_line(asdict(row)))
    registration: dict[str, object] = {
        "schema": "bar-walk-forward-v1" if null is None else "bar-refit-null-v1",
        "declaration": asdict(model),
        "inputs_sha256": inputs.hexdigest(),
        "trials": [asdict(trial) for trial in model.model.trials],
    }
    if null is not None:
        registration["null"] = {**asdict(null), "block_ms": null.block_ms}
    run.mkdir(mode=0o700)
    _publish(run / "declaration.json", registration)


def _record_result[Report: (BarWalkForwardReport, BarRefitNullReport)](
    run: Path, evaluate: Callable[[], Report]
) -> Report:
    result = run / "result.json"
    try:
        report = evaluate()
    except ValueError:
        _publish(result, {"status": "failed", "code": "invalid_input"})
        raise
    except Exception:
        _publish(result, {"status": "failed", "code": "evaluation_error"})
        raise

    _publish(result, {"status": "completed", "report": asdict(report)})
    return report


def record_bar_walk_forward(
    run: Path, declaration: BarWalkForwardDeclaration, rows: tuple[LabelInterval, ...]
) -> BarWalkForwardReport:
    _register(run, declaration, rows)
    return _record_result(run, lambda: walk_forward_bar_drift(declaration, rows))


def record_bar_refit_null(
    run: Path, declaration: BarDayNullDeclaration, model: BarWalkForwardDeclaration, rows: tuple[LabelInterval, ...]
) -> BarRefitNullReport:
    _register(run, model, rows, null=declaration)
    return _record_result(run, lambda: bar_refit_null(declaration, model, rows))
