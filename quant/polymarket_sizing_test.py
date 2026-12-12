from __future__ import annotations

from dataclasses import replace
from decimal import Decimal as D
from decimal import localcontext
from typing import cast

import pytest

from quant.polymarket_sizing import KellyDeclaration, SizingInputs, size_tranche


@pytest.fixture
def declaration() -> KellyDeclaration:
    return KellyDeclaration(D(".25"), D(".8"))


@pytest.fixture
def inputs() -> SizingInputs:
    return SizingInputs(
        p_lb=D(".65"),
        all_in_cost=D(".5"),
        bankroll=D("40"),
        shared_cash_remaining=D("10"),
        condition_cash_committed=D("0"),
        depth=D("10"),
        minimum_size=D(".25"),
        size_tick=D(".25"),
        tranches_taken=0,
        after_loss=False,
    )


@pytest.mark.parametrize("fraction,slope", [(".3", ".8"), (".25", "1.1")])
def test_rejects_undeclared_fraction_or_expansive_slope(fraction: str, slope: str) -> None:
    with pytest.raises(ValueError):
        KellyDeclaration(D(fraction), D(slope))


@pytest.mark.parametrize(
    "changes",
    [
        {"p_lb": D("NaN")},
        {"p_lb": D("1.01")},
        {"p_lb": 0.6},
        {"all_in_cost": D("1")},
        {"all_in_cost": D("0")},
        {"shared_cash_remaining": D("-1")},
        {"size_tick": D("0")},
        {"tranches_taken": 4},
        {"after_loss": 1},
    ],
)
def test_rejects_invalid_inputs(inputs: SizingInputs, changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        replace(inputs, **changes)  # type: ignore[arg-type]


def test_rejects_unknown_declaration_field() -> None:
    with pytest.raises(TypeError):
        KellyDeclaration(**cast(dict[str, D], {"fraction": D(".25"), "slope": D(".8"), "extra": D("0")}))


@pytest.mark.parametrize("bound", [".49", ".5"])
def test_nonpositive_fee_adjusted_edge_is_zero(declaration: KellyDeclaration, inputs: SizingInputs, bound: str) -> None:
    result = size_tranche(declaration, replace(inputs, p_lb=D(bound)))
    assert (result.fraction, result.shares, result.cash, result.status) == (D("0"), D("0"), D("0"), "edge")


def test_binary_kelly_math(declaration: KellyDeclaration, inputs: SizingInputs) -> None:
    result = size_tranche(declaration, inputs)
    assert (result.fraction, result.shares, result.cash, result.status) == (D(".06"), D("4.75"), D("2.375"), "sized")


@pytest.mark.parametrize(
    "cash,depth,bankroll,committed,shares",
    [
        ("1.11", "10", "40", "0", "2"),
        ("10", "1.49", "40", "0", "1.25"),
        ("10", "10", "400", "0", "5"),
        ("10", "10", "40", "2", ".75"),
        ("10", "10", "40", "3", "0"),
    ],
)
def test_caps_round_down(
    declaration: KellyDeclaration,
    inputs: SizingInputs,
    cash: str,
    depth: str,
    bankroll: str,
    committed: str,
    shares: str,
) -> None:
    result = size_tranche(
        declaration,
        replace(
            inputs,
            shared_cash_remaining=D(cash),
            depth=D(depth),
            bankroll=D(bankroll),
            condition_cash_committed=D(committed),
        ),
    )
    assert (result.shares, result.cash) == (D(shares), D(shares) * inputs.all_in_cost)


def test_shared_cash_is_consumed_across_conditions(declaration: KellyDeclaration, inputs: SizingInputs) -> None:
    initial_cash = D("3")
    cash = initial_cash
    sizes = []
    for _ in ("BTC", "ETH", "SOL"):
        result = size_tranche(declaration, replace(inputs, shared_cash_remaining=cash))
        cash -= result.cash
        sizes.append(result.shares)
    assert sizes == [D("4.75"), D("1.25"), D("0")]
    assert cash == 0


@pytest.mark.parametrize(
    "taken,probability,status",
    [(0, ".539", "edge"), (1, ".559", "edge"), (2, ".579", "edge"), (3, ".95", "tranche_limit")],
)
def test_existing_ladder(
    declaration: KellyDeclaration, inputs: SizingInputs, taken: int, probability: str, status: str
) -> None:
    result = size_tranche(declaration, replace(inputs, tranches_taken=taken, p_lb=D(probability)))
    assert (result.status, result.shares) == (status, D("0"))


def test_size_below_minimum_is_unavailable(declaration: KellyDeclaration, inputs: SizingInputs) -> None:
    result = size_tranche(declaration, replace(inputs, depth=D(".49"), minimum_size=D(".3")))
    assert (result.status, result.shares, result.cash) == ("below_minimum", D("0"), D("0"))


def test_loss_blocks_additions_even_when_other_inputs_improve(
    declaration: KellyDeclaration, inputs: SizingInputs
) -> None:
    first = size_tranche(declaration, inputs)
    after = replace(
        inputs,
        p_lb=D(".95"),
        all_in_cost=D(".3"),
        bankroll=D("37"),
        tranches_taken=1,
        condition_cash_committed=first.cash,
        shared_cash_remaining=inputs.shared_cash_remaining - first.cash,
    )
    assert size_tranche(declaration, after).shares > first.shares
    stopped = size_tranche(declaration, replace(after, after_loss=True))
    assert (stopped.status, stopped.shares, stopped.cash) == ("after_loss", D("0"), D("0"))


def test_probability_haircut_reduces_size_monotonically(declaration: KellyDeclaration, inputs: SizingInputs) -> None:
    sizes = [size_tranche(declaration, replace(inputs, p_lb=p)).shares for p in map(D, [".65", ".63", ".60"])]
    assert sizes == [D("4.75"), D("4"), D("3")]


def test_rounding_is_independent_of_caller_precision(declaration: KellyDeclaration, inputs: SizingInputs) -> None:
    with localcontext(prec=2):
        result = size_tranche(declaration, replace(inputs, shared_cash_remaining=D("0.99999999999999999999999999999")))
    assert (result.shares, result.cash) == (D("1.75"), D(".875"))


@pytest.mark.parametrize("taken,probability", [(0, ".54"), (1, ".56"), (2, ".58")])
def test_exact_ladder_threshold_is_eligible(
    declaration: KellyDeclaration, inputs: SizingInputs, taken: int, probability: str
) -> None:
    result = size_tranche(declaration, replace(inputs, tranches_taken=taken, p_lb=D(probability)))
    assert result.status == "sized"


@pytest.mark.parametrize("fraction,slope,expected", [(".5", ".8", ".12"), (".25", "0", "0")])
def test_declared_fraction_and_shrinkage(inputs: SizingInputs, fraction: str, slope: str, expected: str) -> None:
    result = size_tranche(KellyDeclaration(D(fraction), D(slope)), inputs)
    assert result.fraction == D(expected)
