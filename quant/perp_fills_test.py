from __future__ import annotations

from fractions import Fraction

import pytest

from quant.perp_fills import account


def fill(
    tid: int, start: str, side: str, size: str, pnl: str = "0", *, coin: str = "BTC", fee_token: str = "USDC"
) -> dict[str, object]:
    return {
        "tid": tid,
        "time": tid,
        "coin": coin,
        "startPosition": start,
        "side": side,
        "sz": size,
        "px": "10",
        "closedPnl": pnl,
        "fee": "0.5",
        "feeToken": fee_token,
        "crossed": side == "A",
    }


def test_reconstructs_scaling_and_reversal_with_open_inventory() -> None:
    fills = [fill(1, "0", "B", "2"), fill(2, "2", "B", "1"), fill(3, "3", "A", "1", "3"), fill(4, "2", "A", "4", "-5")]
    funding = [{"time": 3, "hash": "1", "delta": {"type": "funding", "coin": "BTC", "usdc": "-1"}}]
    result = account(fills, funding, {"BTC"})
    assert result["steps"] == [
        {
            "time": 1,
            "id": 1,
            "coin": "BTC",
            "action": "open",
            "role": "maker",
            "closed_size": 0,
            "opened_size": 2,
            "end": 2,
            "notional": 20,
            "closed_pnl": 0,
            "fee": Fraction(1, 2),
        },
        {
            "time": 2,
            "id": 2,
            "coin": "BTC",
            "action": "increase",
            "role": "maker",
            "closed_size": 0,
            "opened_size": 1,
            "end": 3,
            "notional": 10,
            "closed_pnl": 0,
            "fee": Fraction(1, 2),
        },
        {
            "time": 3,
            "id": 3,
            "coin": "BTC",
            "action": "reduce",
            "role": "taker",
            "closed_size": 1,
            "opened_size": 0,
            "end": 2,
            "notional": 10,
            "closed_pnl": 3,
            "fee": Fraction(1, 2),
        },
        {
            "time": 4,
            "id": 4,
            "coin": "BTC",
            "action": "reverse",
            "role": "taker",
            "closed_size": 2,
            "opened_size": 2,
            "end": -2,
            "notional": 40,
            "closed_pnl": -5,
            "fee": Fraction(1, 2),
        },
    ]
    assert result["observed_net_cash_pnl"] == -5
    assert result["observed_realized_drawdown"] == Fraction(11, 2)
    assert result["ending_positions"] == {"BTC": -2}


def test_flags_partial_inventory_and_excludes_other_markets() -> None:
    result = account([fill(1, "3", "A", "1"), fill(2, "4", "A", "1"), fill(3, "0", "B", "1", coin="@2")], [], {"BTC"})
    assert result["starting_inventory"] == {"BTC": 3}
    assert result["position_gaps"] == [{"coin": "BTC", "id": 2, "expected": 2, "reported": 4}]
    assert result["excluded_fills"] == {"@2": 1}


def test_rejects_non_settlement_fee_currency() -> None:
    with pytest.raises(ValueError):
        account([fill(1, "0", "B", "1", fee_token="BTC")], [], {"BTC"})


def test_rejects_duplicate_fill_ids() -> None:
    with pytest.raises(ValueError):
        account([fill(1, "0", "B", "1"), fill(1, "1", "B", "1")], [], {"BTC"})


def test_empty_page_cannot_supply_a_drawdown_or_a_closing_fill_mean() -> None:
    result = account([], [], {"BTC"})
    assert result["history_completeness"] == "unverified"
    assert result["observed_realized_drawdown"] is None
    assert result["mean_gross_pnl_per_closing_fill"] is None


def test_rebate_increases_cash_pnl_on_a_full_exit() -> None:
    exit_fill = fill(2, "-1", "B", "1", "3")
    exit_fill["fee"] = "-0.25"
    result = account([exit_fill, fill(1, "0", "A", "1")], [], {"BTC"})
    assert result["observed_net_cash_pnl"] == Fraction(11, 4)
    assert result["ending_positions"] == {}


def test_summarizes_turnover_by_action_and_role_with_net_cash_costs() -> None:
    fills = [fill(1, "0", "B", "2"), fill(2, "2", "A", "1", "3"), fill(3, "1", "A", "2", "-1")]
    funding = [{"time": 3, "hash": "1", "delta": {"type": "funding", "coin": "BTC", "usdc": "-1"}}]
    result = account(fills, funding, {"BTC"})

    assert result["execution_by_action_and_role"] == {
        "open": {"maker": {"fills": 1, "notional": 20}},
        "reduce": {"taker": {"fills": 1, "notional": 10}},
        "reverse": {"taker": {"fills": 1, "notional": 20}},
    }
    assert result["observed_net_cash_bps_of_turnover"] == -100


def test_funding_without_fills_has_no_turnover_normalization() -> None:
    funding = [{"time": 1, "hash": "1", "delta": {"type": "funding", "coin": "BTC", "usdc": "2"}}]
    result = account([], funding, {"BTC"})

    assert result["observed_net_cash_bps_of_turnover"] is None


def test_response_order_can_reconcile_same_timestamp_fills() -> None:
    fills = [fill(3, "0", "B", "2"), fill(1, "2", "A", "1"), fill(2, "1", "A", "1")]
    for row in fills:
        row["time"] = 1

    assert account(fills, [], {"BTC"}, response_tie_order=True)["position_gaps"] == []
