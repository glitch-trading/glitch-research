from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from uuid import UUID

import pytest

from quant.wallet_skill import Episode, Fill, Outcome, score_episode


@pytest.fixture
def episode() -> Episode:
    return Episode(
        wallet_id=UUID("c19dbfaa-f683-4c62-9fab-e47b9a563759"),
        condition_id="condition-1",
        asset="BTC",
        duration="5m",
        inventory_history="purchase_only",
        winning_outcome="up",
        fills=(
            Fill("fill-1", "up", Decimal("0.95"), Decimal("2"), Decimal("0.02")),
            Fill("fill-2", "up", Decimal("0.80"), Decimal("1"), Decimal("0.01")),
        ),
    )


def test_episode_schema_rejects_unknown_fields(episode: Episode) -> None:
    with pytest.raises(TypeError):
        replace(episode, surprise=True)  # type: ignore[call-arg]


def test_duplicate_fill_is_rejected(episode: Episode) -> None:
    with pytest.raises(ValueError):
        score_episode(replace(episode, fills=(episode.fills[0],) * 2))


@pytest.mark.parametrize("price", [Decimal("NaN"), Decimal("1.01")])
def test_invalid_price_is_rejected(episode: Episode, price: Decimal) -> None:
    with pytest.raises(ValueError):
        score_episode(replace(episode, fills=(replace(episode.fills[0], price=price),)))


def test_missing_fee_is_unavailable(episode: Episode) -> None:
    result = score_episode(replace(episode, fills=(replace(episode.fills[0], fee=None),)))
    assert result.status == "unavailable"
    assert result.reasons == ("missing_cost",)


def test_missing_inventory_and_outcome_are_both_retained(episode: Episode) -> None:
    result = score_episode(replace(episode, inventory_history="missing", winning_outcome=None))
    assert result.status == "unavailable"
    assert result.reasons == ("missing_inventory_history", "unresolved")


def test_inventory_changes_are_censored(episode: Episode) -> None:
    result = score_episode(replace(episode, inventory_history="other_movements"))
    assert result.status == "unavailable"
    assert result.reasons == ("unsupported_inventory_movements",)


def test_mixed_directions_are_censored(episode: Episode) -> None:
    result = score_episode(replace(episode, fills=(episode.fills[0], replace(episode.fills[1], outcome="down"))))
    assert result.status == "unavailable"
    assert result.reasons == ("mixed_outcomes",)


@pytest.mark.parametrize(
    ("winning_outcome", "expected_edge"),
    [("up", Fraction(9, 100)), ("down", Fraction(-91, 100))],
)
def test_edge_accounts_for_weighted_cost_and_total_fees(
    episode: Episode, winning_outcome: Outcome, expected_edge: Fraction
) -> None:
    result = score_episode(replace(episode, winning_outcome=winning_outcome))
    assert result.status == "scored"
    assert (result.entry_price, result.fee_per_share, result.edge) == (Fraction(9, 10), Fraction(1, 100), expected_edge)


def test_pseudonym_must_be_an_opaque_uuid(episode: Episode) -> None:
    with pytest.raises(ValueError):
        score_episode(replace(episode, wallet_id=UUID(int=0)))


def test_ratio_stays_exact_when_decimal_expansion_repeats(episode: Episode) -> None:
    fill = replace(episode.fills[0], price=Decimal("0.95"), shares=Decimal("3"), fee=Decimal("0.01"))
    result = score_episode(replace(episode, fills=(fill,)))
    assert result.status == "scored"
    assert result.fee_per_share == Fraction(1, 300)


def test_missing_price_is_unavailable(episode: Episode) -> None:
    result = score_episode(replace(episode, fills=(replace(episode.fills[0], price=None),)))
    assert result.status == "unavailable"
    assert result.reasons == ("missing_cost",)
