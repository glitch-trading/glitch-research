from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path

from quant._json import fields, json_object, string

DECLARATION: dict[str, str | int | float] = {
    "study_id": "hype-carry-forward-001",
    "asset": "HYPE",
    "mode": "paper",
    "start_utc": "2027-01-01T00:00:00+00:00",
    "hours": 4800,
    "budget_usdc": 100.0,
    "spot_budget_usdc": 25.0,
    "spot_fill_cost_bps": 24.0,
    "perp_fill_cost_bps": 19.0,
    "perp_maintenance_fraction": 0.05,
    "funding_lookback_hours": 24,
    "window_hours": 960,
    "bootstrap_block_hours": 168,
    "bootstrap_replicates": 2000,
    "bootstrap_seed": 53,
    "entry": "Buy spot and short equal fixed units at first mark. Spot budget includes entry cost.",
    "funding": "Settle signed rate times short units times current perp mark before decisions. Zero at entry.",
    "exit": "Close both legs at first sampled margin breach, negative trailing sum of 24 hourly funding rates, or horizon, in that priority order. No reentry or transfers.",
    "margin": "Check hourly perp equity less maintenance and estimated closing cost. Close at sampled marks with modeled costs on breach.",
    "windows": "Partition the single equity path into five 40-day windows including idle hours and all fill costs.",
    "bootstrap": "Circular moving blocks of hourly net equity changes, truncated to the horizon. Use empirical 5th and 95th percentiles. Conditional on this realized path.",
    "pass_rule": "Positive net PnL and positive bootstrap lower bound and zero sampled margin breaches.",
}
DECLARATION_SHA256 = "b4fd76b5bc1229d4c8549053cad8a940e1d09aec364c6876851e2c9ab3e55cee"
START = int(datetime.fromisoformat(str(DECLARATION["start_utc"])).timestamp())
HOURS = int(DECLARATION["hours"])


@dataclass(frozen=True)
class Observation:
    timestamp: int
    spot: float
    perp: float
    funding_rate: float


@dataclass(frozen=True)
class Balance:
    hour: int
    spot_equity_usdc: float
    perp_equity_usdc: float
    perp_maintenance_buffer_usdc: float | None
    capital_committed_usdc: float


@dataclass(frozen=True)
class Report:
    net_pnl_usdc: float
    max_drawdown_usdc: float
    max_drawdown_hours: int
    margin_breaches: int
    peak_capital_committed_usdc: float
    committed_capital_usdc_hours: float
    window_pnl_usdc: tuple[float, ...]
    profitable_window_share: float
    bootstrap_pnl_90pct_usdc: tuple[float, float]
    passed: bool
    exit_hour: int
    exit_reason: str
    history: tuple[Balance, ...]


def bootstrap(changes: list[float]) -> tuple[float, float]:
    block = int(DECLARATION["bootstrap_block_hours"])
    reps = int(DECLARATION["bootstrap_replicates"])
    prefix = [0.0]
    for change in changes + changes[:block]:
        prefix.append(prefix[-1] + change)
    rng = random.Random(int(DECLARATION["bootstrap_seed"]))
    widths = [min(block, len(changes) - offset) for offset in range(0, len(changes), block)]
    totals = []
    for _ in range(reps):
        total = 0.0
        for width in widths:
            start = rng.randrange(len(changes))
            total += prefix[start + width] - prefix[start]
        totals.append(total)
    totals.sort()
    return totals[reps * 5 // 100], totals[reps * 95 // 100]


def verify_declaration() -> None:
    canonical = json.dumps(DECLARATION, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != DECLARATION_SHA256:
        raise ValueError("declaration hash mismatch")


def evaluate(data: tuple[Observation, ...]) -> Report:
    verify_declaration()
    if len(data) != HOURS + 1 or any(row.timestamp != START + hour * 3600 for hour, row in enumerate(data)):
        raise ValueError("expected every UTC hour in the frozen horizon, including both endpoints")
    if data[0].funding_rate != 0 or any(
        not (1e-9 <= row.spot <= 1e9 and 1e-9 <= row.perp <= 1e9 and -1 <= row.funding_rate <= 1) for row in data
    ):
        raise ValueError("expected finite prices from 1e-9 to 1e9, funding rates from -1 to 1, and zero entry funding")
    entry = data[0]
    budget = float(DECLARATION["budget_usdc"])
    spot_budget = float(DECLARATION["spot_budget_usdc"])
    spot_cost = float(DECLARATION["spot_fill_cost_bps"]) / 10_000
    perp_cost = float(DECLARATION["perp_fill_cost_bps"]) / 10_000
    maintenance = float(DECLARATION["perp_maintenance_fraction"])
    lookback = int(DECLARATION["funding_lookback_hours"])
    window = int(DECLARATION["window_hours"])
    units = spot_budget / (entry.spot * (1 + spot_cost))
    perp_cash = budget - spot_budget - units * entry.perp * perp_cost
    funding = 0.0
    history: list[Balance] = []
    exit_reason = ""
    exit_hour = HOURS
    for hour, row in enumerate(data):
        if exit_reason:
            closed = history[-1]
            history.append(Balance(hour, closed.spot_equity_usdc, closed.perp_equity_usdc, None, 0.0))
            continue
        funding += units * row.perp * row.funding_rate
        spot = units * row.spot
        perp = perp_cash + units * (entry.perp - row.perp) + funding
        buffer = perp - units * row.perp * (maintenance + perp_cost)
        if buffer <= 0:
            exit_reason = "margin_breach"
        elif hour >= lookback and sum(item.funding_rate for item in data[hour - lookback + 1 : hour + 1]) < 0:
            exit_reason = "funding_reversal"
        elif hour == HOURS:
            exit_reason = "horizon"
        if exit_reason:
            exit_hour = hour
            spot -= spot * spot_cost
            perp -= units * row.perp * perp_cost
        history.append(Balance(hour, spot, perp, buffer, 0.0 if exit_reason else budget))

    equity = [point.spot_equity_usdc + point.perp_equity_usdc for point in history]
    baseline = [budget, *equity[1:]]
    changes = [right - left for left, right in zip(baseline, baseline[1:])]
    windows = tuple(baseline[end] - baseline[end - window] for end in range(window, HOURS + 1, window))
    peak, peak_hour = budget, 0
    max_drawdown, max_duration = 0.0, 0
    underwater = False
    for hour, value in enumerate(equity):
        max_drawdown = max(max_drawdown, peak - value)
        if underwater or value < peak:
            max_duration = max(max_duration, hour - peak_hour)
        underwater = value < peak
        if not underwater:
            peak, peak_hour = value, hour
    interval = bootstrap(changes)
    pnl = equity[-1] - budget
    breaches = int(exit_reason == "margin_breach")
    return Report(
        net_pnl_usdc=pnl,
        max_drawdown_usdc=max_drawdown,
        max_drawdown_hours=max_duration,
        margin_breaches=breaches,
        peak_capital_committed_usdc=budget,
        committed_capital_usdc_hours=budget * exit_hour,
        window_pnl_usdc=windows,
        profitable_window_share=sum(pnl > 0 for pnl in windows) / len(windows),
        bootstrap_pnl_90pct_usdc=interval,
        passed=pnl > 0 and interval[0] > 0 and breaches == 0,
        exit_hour=exit_hour,
        exit_reason=exit_reason,
        history=tuple(history),
    )


def number(value: object) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or abs(value) > 1e9 or not isfinite(value):
        raise ValueError("expected a finite numeric observation")
    return float(value)


def observation(value: object) -> Observation:
    timestamp, spot, perp, rate = fields(value, "timestamp", "spot", "perp", "funding_rate")
    if type(timestamp) is not int:
        raise ValueError("expected UTC epoch seconds")
    return Observation(timestamp, number(spot), number(perp), number(rate))


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen HYPE paper carry study")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("declaration", help="Print frozen parameters and SHA-256")
    commands.add_parser("demo", help="Evaluate a synthetic funding reversal")
    run = commands.add_parser("evaluate", help="Evaluate a complete observed HYPE archive")
    run.add_argument("archive", type=Path, help="JSON with asset, source, and hourly observations")
    args = parser.parse_args()
    output: dict[str, object] = {"declaration_sha256": DECLARATION_SHA256, "declaration": DECLARATION}
    try:
        verify_declaration()
        if args.command == "demo":
            rows = tuple(
                Observation(START + hour * 3600, 25.0, 25.0, -0.001 if hour else 0.0) for hour in range(HOURS + 1)
            )
            output.update(synthetic=True, report=asdict(evaluate(rows)))
        elif args.command == "evaluate":
            if datetime.now(timezone.utc).timestamp() < START + HOURS * 3600:
                raise ValueError("the prospective horizon has not ended")
            raw = args.archive.read_bytes()
            asset, source, rows_json = fields(
                json.loads(raw, object_pairs_hook=json_object), "asset", "source", "observations"
            )
            if asset != "HYPE" or not string(source).strip() or not isinstance(rows_json, list):
                raise ValueError("expected HYPE archive with source provenance and hourly observations")
            report = evaluate(tuple(map(observation, rows_json)))
            output.update(source=source, archive_sha256=hashlib.sha256(raw).hexdigest(), report=asdict(report))
        print(json.dumps(output, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
