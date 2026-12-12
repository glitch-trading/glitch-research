from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from collections.abc import Collection
from fractions import Fraction
from pathlib import Path

from quant._json import json_object, milliseconds, string


def _list(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("expected an array")
    return list(value)


def _field(row: object, key: str) -> object:
    if not isinstance(row, dict) or key not in row:
        raise ValueError(f"expected field {key}")
    return row[key]


def _decimal(value: object) -> Fraction:
    raw = string(value)
    if re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", raw) is None:
        raise ValueError("expected a signed decimal string")
    return Fraction(raw)


def _time(row: object) -> int:
    return milliseconds(_field(row, "time"))


def account(
    fills: object, funding: object, markets: Collection[str], *, response_tie_order: bool = False
) -> dict[str, object]:
    fill_rows = _list(fills)
    funding_rows = _list(funding)
    if not markets:
        raise ValueError("expected a nonempty perpetual market universe")

    starting: dict[str, Fraction] = {}
    positions: dict[str, Fraction] = {}
    gaps: list[dict[str, object]] = []
    steps: list[dict[str, object]] = []
    excluded_fills: Counter[str] = Counter()
    excluded_funding: Counter[str] = Counter()
    seen_fills: set[tuple[str, int]] = set()
    coin_times: Counter[tuple[str, int]] = Counter()
    seen_funding: set[tuple[str, int, str]] = set()
    cash: defaultdict[int, Fraction] = defaultdict(Fraction)
    notional_by_role: defaultdict[str, Fraction] = defaultdict(Fraction)
    action_role_count: Counter[tuple[str, str]] = Counter()
    action_role_notional: defaultdict[tuple[str, str], Fraction] = defaultdict(Fraction)
    gross = fees = funding_total = Fraction()
    closing_fills = wins = 0

    def fill_order(row: object) -> tuple[int, int]:
        return _time(row), milliseconds(_field(row, "tid"))

    for row in sorted(fill_rows, key=_time if response_tie_order else fill_order):
        coin = string(_field(row, "coin"))
        if coin not in markets:
            excluded_fills[coin] += 1
            continue
        time, tid = fill_order(row)
        if (coin, tid) in seen_fills:
            raise ValueError(f"duplicate fill ID {tid} for {coin}")
        seen_fills.add((coin, tid))
        coin_times[coin, time] += 1
        start = _decimal(_field(row, "startPosition"))
        side = string(_field(row, "side"))
        size = _decimal(_field(row, "sz"))
        price = _decimal(_field(row, "px"))
        crossed = _field(row, "crossed")
        if side not in ("A", "B") or size <= 0 or price <= 0 or not isinstance(crossed, bool):
            raise ValueError("expected side A or B, positive size and price, and boolean crossed")
        if string(_field(row, "feeToken")) != "USDC":
            raise ValueError("expected fees denominated in USDC")
        fee = _decimal(_field(row, "fee"))
        pnl = _decimal(_field(row, "closedPnl"))
        delta = size if side == "B" else -size
        end = start + delta
        closed = min(abs(start), size) if start * delta < 0 else Fraction()
        opened = size - closed
        if pnl and not closed:
            raise ValueError("expected closed PnL only when a fill closes quantity")

        if coin not in positions:
            if start:
                starting[coin] = start
        elif positions[coin] != start:
            gaps.append({"coin": coin, "id": tid, "expected": positions[coin], "reported": start})
        positions[coin] = end

        if not start:
            action = "open"
        elif not closed:
            action = "increase"
        elif not end:
            action = "close"
        elif opened:
            action = "reverse"
        else:
            action = "reduce"

        role = "taker" if crossed else "maker"
        notional = size * price
        notional_by_role[role] += notional
        action_role_count[action, role] += 1
        action_role_notional[action, role] += notional
        steps.append(
            {
                "time": time,
                "id": tid,
                "coin": coin,
                "action": action,
                "role": role,
                "closed_size": closed,
                "opened_size": opened,
                "end": end,
                "notional": notional,
                "closed_pnl": pnl,
                "fee": fee,
            }
        )
        if closed:
            closing_fills += 1
            wins += pnl > 0
        gross += pnl
        fees += fee
        cash[time] += pnl - fee

    for row in funding_rows:
        delta_row = _field(row, "delta")
        if string(_field(delta_row, "type")) != "funding":
            raise ValueError("expected a funding ledger event")
        coin = string(_field(delta_row, "coin"))
        if coin not in markets:
            excluded_funding[coin] += 1
            continue
        time = _time(row)
        key = (coin, time, string(_field(row, "hash")))
        if key in seen_funding:
            raise ValueError(f"duplicate funding event for {coin} at {time}")
        seen_funding.add(key)
        amount = _decimal(_field(delta_row, "usdc"))
        funding_total += amount
        cash[time] += amount

    peak = running = drawdown = Fraction()
    for time in sorted(cash):
        running += cash[time]
        peak = max(peak, running)
        drawdown = max(drawdown, peak - running)

    execution: dict[str, dict[str, dict[str, int | Fraction]]] = {}
    for (action, role), count in sorted(action_role_count.items()):
        execution.setdefault(action, {})[role] = {"fills": count, "notional": action_role_notional[action, role]}
    turnover = sum(notional_by_role.values(), Fraction())

    return {
        "steps": steps,
        "starting_inventory": starting,
        "ending_positions": {coin: size for coin, size in positions.items() if size},
        "position_gaps": gaps,
        "same_market_timestamp_groups": sum(count > 1 for count in coin_times.values()),
        "same_timestamp_order": "response" if response_tie_order else "trade_id",
        "excluded_fills": dict(excluded_fills),
        "excluded_funding": dict(excluded_funding),
        "fill_rows": len(fill_rows),
        "funding_rows": len(funding_rows),
        "fill_page_at_limit": len(fill_rows) >= 2000,
        "funding_page_at_limit": len(funding_rows) >= 500,
        "history_completeness": "unverified",
        "closed_pnl": gross,
        "fees": fees,
        "funding": funding_total,
        "observed_net_cash_pnl": running,
        "observed_net_cash_bps_of_turnover": 10_000 * running / turnover if turnover else None,
        "observed_realized_drawdown": drawdown if cash else None,
        "maker_taker_notional": dict(notional_by_role),
        "execution_by_action_and_role": execution,
        "closing_fills": closing_fills,
        "positive_gross_closing_fills": wins,
        "mean_gross_pnl_per_closing_fill": gross / closing_fills if closing_fills else None,
    }


def _read(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=json_object)


def _encode(value: object) -> str:
    if isinstance(value, Fraction):
        return str(value)
    raise TypeError(f"cannot encode {type(value).__name__}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct observed perpetual fills and funding from offline JSON.")
    parser.add_argument("meta", type=Path)
    parser.add_argument("fills", type=Path)
    parser.add_argument("funding", type=Path)
    parser.add_argument("--response-tie-order", action="store_true", help="Keep input order within each timestamp.")
    args = parser.parse_args()
    try:
        universe = _list(_field(_read(args.meta), "universe"))
        markets = {string(_field(row, "name")) for row in universe}
        report = account(_read(args.fills), _read(args.funding), markets, response_tie_order=args.response_tie_order)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, default=_encode, indent=2))


if __name__ == "__main__":
    main()
