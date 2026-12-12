from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from quant._json import fields, json_object, milliseconds, nonempty_text

SERIES = ("growth_mode", "deployer_fee", "protocol_fee")


def _load(raw: bytes) -> object:
    return json.loads(raw.decode("utf-8"), object_pairs_hook=json_object)


def _observe(record: object, directory: Path, collect_from_ms: int) -> dict[str, str | int]:
    observed_at, source, artifact = fields(record, "observed_at_ms", "source", "artifact")
    observed_at_ms = milliseconds(observed_at)
    if observed_at_ms < collect_from_ms:
        raise ValueError("observation predates the declared collection start")
    source = nonempty_text(source)
    raw = (directory / nonempty_text(artifact)).read_bytes()
    if not raw:
        raise ValueError("expected a nonempty evidence artifact")
    return {"observed_at_ms": observed_at_ms, "source": source, "sha256": hashlib.sha256(raw).hexdigest()}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record an offline receipt for saved prospective HIP-3 fee observations.",
        epilog=(
            "The capture JSON requires market, growth_mode, deployer_fee and protocol_fee. Each series is null "
            "or an object with observed_at_ms (UTC epoch milliseconds), source (a reviewable locator), and "
            "artifact (a local file path resolved from the capture manifest directory). Save only post-publication "
            "observations. Preserve the raw market growth-mode metadata, deployer fee-scale metadata, and the "
            "official dated protocol fee schedule, including any last-change fields supplied by the source. "
            "The receipt checks supplied times and artifacts. Review provenance and contents separately. "
            "Exit codes: 0 if all artifacts are present, 1 for missing series, 2 for invalid input."
        ),
    )
    parser.add_argument("declaration", type=Path, help="published study declaration JSON")
    parser.add_argument("capture", type=Path, help="saved observations manifest JSON")
    args = parser.parse_args()
    try:
        declaration = args.declaration.read_bytes()
        study_id, market, start, assumptions = fields(
            _load(declaration), "study_id", "market", "collect_from_ms", "assumptions"
        )
        study_id = nonempty_text(study_id)
        market = nonempty_text(market)
        collect_from_ms = milliseconds(start)
        assumption_names = ("tier", "referral", "builder")
        declared_assumptions = dict(
            zip(assumption_names, map(nonempty_text, fields(assumptions, *assumption_names)), strict=True)
        )
        capture_market, *records = fields(_load(args.capture.read_bytes()), "market", *SERIES)
        if capture_market != market:
            raise ValueError("capture market must match the declared market")
        observations = {
            name: _observe(record, args.capture.parent, collect_from_ms)
            for name, record in zip(SERIES, records, strict=True)
            if record is not None
        }
    except (OSError, ValueError) as error:
        parser.error(str(error))
    missing = [name for name in SERIES if name not in observations]
    print(
        json.dumps(
            {
                "study_id": study_id,
                "declaration_sha256": hashlib.sha256(declaration).hexdigest(),
                "market": market,
                "assumptions": declared_assumptions,
                "observations": observations,
                "missing": missing,
                "coverage": "point_observations_only",
                "source_review": "required",
            },
            indent=2,
        )
    )
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
