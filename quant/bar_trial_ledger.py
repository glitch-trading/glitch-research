from __future__ import annotations

import json
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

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


def record_bar_walk_forward(
    run: Path, declaration: BarWalkForwardDeclaration, rows: tuple[LabelInterval, ...]
) -> BarWalkForwardReport:
    inputs = sha256()
    for row in rows:
        inputs.update(_json_line(asdict(row)))
    run.mkdir(mode=0o700)
    _publish(
        run / "declaration.json",
        {
            "schema": "bar-walk-forward-v1",
            "declaration": asdict(declaration),
            "inputs_sha256": inputs.hexdigest(),
            "trials": [asdict(trial) for trial in declaration.model.trials],
        },
    )

    result = run / "result.json"
    try:
        report = walk_forward_bar_drift(declaration, rows)
    except ValueError:
        _publish(result, {"status": "failed", "code": "invalid_input"})
        raise
    except Exception:
        _publish(result, {"status": "failed", "code": "evaluation_error"})
        raise

    _publish(result, {"status": "completed", "report": asdict(report)})
    return report
