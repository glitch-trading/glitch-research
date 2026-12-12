from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from random import Random
from typing import cast
from uuid import UUID

import pytest

from quant.wallet_randomization import EventEpisode, randomize_direction
from quant.wallet_skill import Episode, Fill, Outcome, ScoredEpisode, score_episode

WALLET = UUID("00000000-0000-4000-8000-000000000001")


def scored(
    index: int,
    outcome: Outcome = "up",
    *,
    price: Decimal = Decimal("0.5"),
    side: Outcome = "up",
    shares: Decimal = Decimal(2),
) -> EventEpisode:
    fill = Fill(str(index), side, price, shares, shares / 100)
    result = score_episode(Episode(WALLET, str(index), "BTC", "5m", "purchase_only", outcome, (fill,)))
    assert result.status == "scored"
    return EventEpisode(str(index), result)


@pytest.mark.parametrize(
    "episodes",
    [
        (),
        (scored(0), scored(0)),
        (replace(scored(0), event_id=" "),),
        (scored(0), EventEpisode("1", replace(scored(1).episode, wallet_id=UUID(int=0)))),
    ],
)
def test_rejects_empty_or_inconsistent_wallet_sample(episodes: tuple[EventEpisode, ...]) -> None:
    with pytest.raises(ValueError):
        randomize_direction(episodes, seed=20)


def test_rejects_unavailable_episode() -> None:
    fill = Fill("missing", "up", None, Decimal(2), Decimal(0))
    unavailable = score_episode(Episode(WALLET, "missing", "BTC", "5m", "purchase_only", "up", (fill,)))
    with pytest.raises(ValueError):
        randomize_direction((EventEpisode("event", cast(ScoredEpisode, unavailable)),), seed=20)


def test_rejects_non_integer_seed() -> None:
    with pytest.raises(ValueError):
        randomize_direction((scored(0),), seed=True)


def test_keeps_fees_in_mean_edge_and_weights_each_episode_equally() -> None:
    episodes = (scored(0, price=Decimal("0.95")), scored(1, "down", price=Decimal("0.15"), shares=Decimal(20)))
    assert randomize_direction(episodes, seed=20).mean_edge == Fraction(-3, 50)


def test_related_conditions_share_one_sign() -> None:
    episodes = tuple(replace(scored(index), event_id="shared") for index in range(24))
    result = randomize_direction(episodes, seed=20)
    assert result.event_count == 1
    assert Fraction(47, 100) < result.p_value < Fraction(53, 100)


def test_cancelling_conditions_count_all_randomized_ties() -> None:
    episodes = (scored(0), replace(scored(1, "down"), event_id="0"))
    assert randomize_direction(episodes, seed=20).p_value == 1


def test_planted_directional_edge_reaches_monte_carlo_floor() -> None:
    episodes = tuple(scored(index) for index in range(24))
    assert randomize_direction(episodes, seed=20).p_value == Fraction(1, 10_001)


def test_seeded_result_is_invariant_to_episode_order() -> None:
    episodes = (scored(0), scored(1, "down"), scored(2, price=Decimal("0.4")))
    assert randomize_direction(episodes, seed=20) == randomize_direction(tuple(reversed(episodes)), seed=20)


def test_symmetric_synthetic_null_has_approximately_uniform_p_values() -> None:
    null = Random(20)
    quartiles = [0, 0, 0, 0]
    for trial in range(128):
        episodes = []
        for index in range(16):
            price = Decimal(2**index) / Decimal(2**18)
            if null.getrandbits(1):
                episodes.append(scored(index, price=price))
            else:
                episodes.append(scored(index, price=1 - price, side="down"))
        p_value = randomize_direction(tuple(episodes), seed=trial).p_value
        quartiles[min(3, int(4 * p_value))] += 1
    assert all(17 <= count <= 47 for count in quartiles), quartiles
