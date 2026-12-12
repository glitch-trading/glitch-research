from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import lcm
from random import Random
from uuid import UUID

from quant.wallet_skill import ScoredEpisode

DRAWS = 10_000


@dataclass(frozen=True, slots=True)
class EventEpisode:
    event_id: str
    episode: ScoredEpisode


@dataclass(frozen=True, slots=True)
class DirectionalRandomization:
    wallet_id: UUID
    episode_count: int
    event_count: int
    mean_edge: Fraction
    seed: int
    draws: int
    p_value: Fraction


def randomize_direction(episodes: tuple[EventEpisode, ...], *, seed: int) -> DirectionalRandomization:
    if type(seed) is not int:
        raise ValueError("Expected an integer randomization seed")
    if not episodes:
        raise ValueError("Expected at least one scored episode")
    if any(not isinstance(item, EventEpisode) or not isinstance(item.episode, ScoredEpisode) for item in episodes):
        raise ValueError("Expected scored episodes with explicit event IDs")

    wallet_id = episodes[0].episode.wallet_id
    if not isinstance(wallet_id, UUID) or wallet_id.version != 4:
        raise ValueError("Expected an opaque version 4 UUID for wallet_id")
    condition_ids: set[str] = set()
    event_edges: dict[str, Fraction] = {}
    summed_edge = Fraction()
    for item in episodes:
        episode = item.episode
        if episode.wallet_id != wallet_id:
            raise ValueError("Expected exactly one wallet per randomization")
        if not isinstance(item.event_id, str) or not item.event_id.strip():
            raise ValueError("Expected a nonempty event ID for each episode")
        if episode.condition_id in condition_ids:
            raise ValueError("Expected unique conditions within the wallet sample")
        condition_ids.add(episode.condition_id)
        summed_edge += episode.edge
        gross_edge = episode.edge + episode.fee_per_share
        event_edges[item.event_id] = event_edges.get(item.event_id, Fraction()) + gross_edge

    denominator = lcm(*(edge.denominator for edge in event_edges.values()))
    weights = tuple(int(event_edges[event_id] * denominator) for event_id in sorted(event_edges))
    random = Random(seed)
    tail_hits = 0
    for _ in range(DRAWS):
        mask = random.getrandbits(len(weights))
        flipped_sum = sum(weight for index, weight in enumerate(weights) if mask & (1 << index))
        tail_hits += flipped_sum <= 0

    return DirectionalRandomization(
        wallet_id,
        len(episodes),
        len(weights),
        summed_edge / len(episodes),
        seed,
        DRAWS,
        Fraction(1 + tail_hits, 1 + DRAWS),
    )
