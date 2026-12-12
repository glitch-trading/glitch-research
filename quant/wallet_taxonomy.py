from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Literal

from quant.wallet_skill import Episode, ScoredEpisode, score_episode

type Role = Literal["maker", "taker"]
type Label = Literal["market_maker_like", "hedge_or_complete_set", "directional", "bot_like"]
type Failure = Literal["invalid_window", "missing_window"]
type Exclusion = Literal["maker_like", "edge_unavailable", "no_positive_taker_edge"]


@dataclass(frozen=True, slots=True)
class Features:
    both_outcomes: Fraction
    inventory_events_per_day: Fraction
    median_holding_seconds: Fraction | None
    trades_per_day: Fraction
    gap_relative_dispersion: Fraction | None
    price_band_shares: tuple[Fraction, Fraction, Fraction]


@dataclass(frozen=True, slots=True)
class Window:
    window_id: str
    features: Features
    episodes: tuple[Episode, ...]
    roles: tuple[tuple[str, Role], ...]


@dataclass(frozen=True, slots=True)
class Declaration:
    window_ids: tuple[str, ...]
    ruleset: Literal["v1"] = field(init=False, default="v1")
    evidence: Literal["exploratory"] = field(init=False, default="exploratory")


@dataclass(frozen=True, slots=True)
class Result:
    label: Label
    features: Features
    maker_notional_share: Fraction
    maker_edge: Fraction | None
    taker_edge: Fraction | None
    total_edge: Fraction | None
    exclusion: Exclusion | None


@dataclass(frozen=True, slots=True)
class Trial:
    window_id: str
    result: Result | None
    failure: Failure | None
    detail: str | None


@dataclass(frozen=True, slots=True)
class Report:
    declaration: Declaration
    trials: tuple[Trial, ...]
    candidate_windows: tuple[str, ...]
    float_fields: tuple[()] = field(init=False, default=())


def _label(features: Features, maker_share: Fraction) -> Label:
    if features.both_outcomes >= Fraction(1, 2):
        return "hedge_or_complete_set"
    dispersion = features.gap_relative_dispersion
    if features.trades_per_day >= 100 and dispersion is not None and dispersion <= Fraction(1, 10):
        return "bot_like"
    if maker_share >= Fraction(3, 4):
        return "market_maker_like"
    return "directional"


def _validate_features(features: Features) -> None:
    rates = (features.both_outcomes, features.inventory_events_per_day, features.trades_per_day)
    optional = (features.median_holding_seconds, features.gap_relative_dispersion)
    bands = features.price_band_shares
    if (
        any(not isinstance(value, Fraction) or value < 0 for value in rates)
        or any(value is not None and (not isinstance(value, Fraction) or value < 0) for value in optional)
        or features.both_outcomes > 1
        or not isinstance(bands, tuple)
        or len(bands) != 3
        or any(not isinstance(value, Fraction) or value < 0 for value in bands)
        or sum(bands) != 1
    ):
        raise ValueError("Expected nonnegative rational features and three price-band shares summing to one")


def _evaluate(window: Window) -> Result:
    _validate_features(window.features)
    if not window.episodes or not all(isinstance(episode, Episode) for episode in window.episodes):
        raise ValueError("Expected at least one normalized episode")
    if len({episode.wallet_id for episode in window.episodes}) != 1:
        raise ValueError("Expected a single wallet per window")
    if len({episode.condition_id for episode in window.episodes}) != len(window.episodes):
        raise ValueError("Expected one episode per condition")
    roles = dict(window.roles)
    if len(roles) != len(window.roles) or any(role not in ("maker", "taker") for role in roles.values()):
        raise ValueError("Expected unique fill IDs with maker or taker roles")

    notional = dict.fromkeys(("maker", "taker"), Fraction())
    edge = dict.fromkeys(("maker", "taker"), Fraction())
    available = True
    fill_ids: set[str] = set()
    for episode in window.episodes:
        score = score_episode(episode)
        if not isinstance(score, ScoredEpisode):
            available = False
        episode_shares = sum((Fraction(fill.shares) for fill in episode.fills), Fraction())
        for fill in episode.fills:
            if fill.fill_id not in roles:
                raise ValueError("Expected a role for every fill")
            role = roles[fill.fill_id]
            if fill.fill_id in fill_ids:
                raise ValueError("Expected unique fill IDs across the window")
            fill_ids.add(fill.fill_id)
            if fill.price is None:
                raise ValueError("Expected observed prices for maker notional share")
            shares = Fraction(fill.shares)
            cost = shares * Fraction(fill.price)
            notional[role] += cost
            if isinstance(score, ScoredEpisode) and fill.fee is not None:
                payout = shares if fill.outcome == episode.winning_outcome else Fraction()
                edge[role] += (payout - cost - Fraction(fill.fee)) / episode_shares

    if roles.keys() != fill_ids:
        raise ValueError("Expected role attributions only for observed fills")
    total_notional = sum(notional.values())
    if not total_notional:
        raise ValueError("Expected positive total notional for maker share")
    maker_share = notional["maker"] / total_notional
    label = _label(window.features, maker_share)
    if not available:
        return Result(label, window.features, maker_share, None, None, None, "edge_unavailable")
    maker_edge = edge["maker"] / len(window.episodes)
    taker_edge = edge["taker"] / len(window.episodes)
    exclusion: Exclusion | None = None
    if taker_edge <= 0:
        exclusion = "maker_like" if maker_edge > 0 else "no_positive_taker_edge"
    return Result(label, window.features, maker_share, maker_edge, taker_edge, maker_edge + taker_edge, exclusion)


def evaluate_taxonomy(declaration: Declaration, windows: tuple[Window, ...]) -> Report:
    ids = declaration.window_ids
    if (
        not isinstance(ids, tuple)
        or not ids
        or any(not isinstance(key, str) or not key.strip() for key in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected unique nonempty declared window IDs")
    by_id = {window.window_id: window for window in windows}
    if len(by_id) != len(windows) or not by_id.keys() <= set(ids):
        raise ValueError("Expected at most one input for each declared window")
    trials: list[Trial] = []
    candidates: list[str] = []
    for key in ids:
        window = by_id.get(key)
        if window is None:
            trials.append(Trial(key, None, "missing_window", None))
            continue
        try:
            result = _evaluate(window)
        except ValueError as error:
            trials.append(Trial(key, None, "invalid_window", str(error)))
            continue
        trials.append(Trial(key, result, None, None))
        if result.exclusion is None:
            candidates.append(key)
    return Report(declaration, tuple(trials), tuple(candidates))
