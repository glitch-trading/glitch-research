from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from uuid import UUID

import pytest

from quant.wallet_skill import Episode, Fill, ScoredEpisode, score_episode
from quant.wallet_taxonomy import Declaration, Features, Window, evaluate_taxonomy

WALLET = UUID("00000000-0000-4000-8000-000000000001")


def window() -> Window:
    return Window(
        "fixture",
        Features(Fraction(0), Fraction(0), Fraction(10), Fraction(2), None, (Fraction(0), Fraction(1), Fraction(0))),
        (
            Episode(
                WALLET,
                "condition",
                "BTC",
                "5m",
                "purchase_only",
                "up",
                (
                    Fill("first", "up", Decimal("0.25"), Decimal("2"), Decimal("0.1")),
                    Fill("second", "up", Decimal("0.5"), Decimal("1"), Decimal("0.1")),
                ),
            ),
        ),
        (("second", "taker"), ("first", "maker")),
    )


@pytest.mark.parametrize(
    ("features", "maker_price", "label"),
    [
        ({}, "0.25", "directional"),
        ({"both_outcomes": Fraction(1)}, "0.25", "hedge_or_complete_set"),
        ({"trades_per_day": Fraction(100), "gap_relative_dispersion": Fraction(1, 10)}, "0.25", "bot_like"),
        ({}, "0.9", "market_maker_like"),
    ],
)
def test_frozen_labels(features: dict[str, Fraction], maker_price: str, label: str) -> None:
    data = window()
    episode = data.episodes[0]
    maker, taker = episode.fills
    data = replace(
        data,
        features=replace(
            data.features,
            both_outcomes=features.get("both_outcomes", data.features.both_outcomes),
            trades_per_day=features.get("trades_per_day", data.features.trades_per_day),
            gap_relative_dispersion=features.get("gap_relative_dispersion"),
        ),
        episodes=(replace(episode, fills=(replace(maker, price=Decimal(maker_price)), taker)),),
    )
    (trial,) = evaluate_taxonomy(Declaration(("fixture",)), (data,)).trials
    assert trial.result is not None
    assert trial.result.label == label


def test_role_edge_reconciles_exactly_and_excludes_maker_only_edge() -> None:
    data = window()
    episode = data.episodes[0]
    maker, taker = episode.fills
    data = replace(data, episodes=(replace(episode, fills=(maker, replace(taker, fee=Decimal("0.6")))),))
    report = evaluate_taxonomy(Declaration(("fixture",)), (data,))
    result = report.trials[0].result
    assert result is not None
    assert (result.maker_edge, result.taker_edge, result.total_edge) == (
        Fraction(7, 15),
        Fraction(-1, 30),
        Fraction(13, 30),
    )
    scored = score_episode(data.episodes[0])
    assert isinstance(scored, ScoredEpisode)
    assert result.total_edge == scored.edge
    assert result.exclusion == "maker_like"
    assert report.candidate_windows == ()


def test_invalid_role_is_recorded_and_missing_trial_is_retained() -> None:
    data = replace(window(), roles=(("first", "other"), ("second", "taker")))  # type: ignore[arg-type]
    report = evaluate_taxonomy(Declaration(("fixture", "missing")), (data,))
    assert tuple(trial.failure for trial in report.trials) == ("invalid_window", "missing_window")


def test_unknown_declaration_fields_are_rejected() -> None:
    with pytest.raises(TypeError):
        Declaration(window_ids=("fixture",), typo=True)  # type: ignore[call-arg]


def test_unresolved_episode_cannot_be_a_candidate() -> None:
    data = window()
    data = replace(data, episodes=(replace(data.episodes[0], winning_outcome=None),))
    report = evaluate_taxonomy(Declaration(("fixture",)), (data,))
    result = report.trials[0].result
    assert result is not None
    assert result.taker_edge is None
    assert result.exclusion == "edge_unavailable"
    assert report.candidate_windows == ()


def test_positive_taker_edge_survives_screen() -> None:
    report = evaluate_taxonomy(Declaration(("fixture",)), (window(),))
    assert report.candidate_windows == ("fixture",)


def test_extra_role_attribution_fails_trial() -> None:
    data = replace(window(), roles=(("unrelated", "maker"), ("second", "taker")))
    (trial,) = evaluate_taxonomy(Declaration(("fixture",)), (data,)).trials
    assert trial.failure == "invalid_window"
