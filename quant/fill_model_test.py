from __future__ import annotations

from dataclasses import fields
from decimal import Decimal
from fractions import Fraction
from typing import Literal

import pytest

from quant import fill_model as model


def event(time: int, kind: model.EventKind, value: str | None = None) -> model.Event:
    return model.Event(time, kind, None if value is None else Decimal(value))


def episode(
    start: int,
    events: tuple[model.Event, ...],
    *,
    cancel: int | None = None,
    side: Literal["buy", "sell"] = "buy",
) -> model.Episode:
    return model.Episode(start, start + 10, cancel, side, Decimal(100), Decimal(2), events)


def test_rejects_unsorted_evidence() -> None:
    with pytest.raises(ValueError):
        episode(0, (event(3, "quote_touch"), event(2, "trade_at_level", "3")))


def test_rejects_quantity_on_quote_touch() -> None:
    with pytest.raises(ValueError):
        event(3, "quote_touch", "3")


def test_report_cannot_carry_realized_pnl() -> None:
    result = model.evaluate((episode(0, (event(1, "trade_through", "1"),)),), declaration())
    assert result.provenance == "model_assumption"
    assert {field.name for field in fields(result)} == {
        "provenance",
        "input_provenance",
        "float_values",
        "trials",
        "declaration",
        "split_crossing_episodes",
    }
    assert {field.name for field in fields(result.trials[0].fit)} == {
        "fill_probability",
        "mean_markout_bps",
        "fills",
        "right_censored",
        "markouts",
        "episodes",
        "failure",
    }


def declaration(*points: model.GridPoint) -> model.Declaration:
    return model.Declaration(20, 2, "synthetic", points or (model.GridPoint(5, Decimal(1)),))


def test_quote_touch_exact_depletion_and_cancels_alone_never_fill() -> None:
    result = model.evaluate(
        (
            episode(0, (event(2, "quote_touch"),)),
            episode(0, (event(2, "trade_at_level", "2"),)),
            episode(0, (event(2, "level_cancellation", "10"), event(3, "quote_touch"))),
        ),
        declaration(),
    )
    assert result.trials[0].fit.fill_probability == 0


def test_censoring_and_tied_events_keep_correct_risk_set() -> None:
    result = model.evaluate(
        (
            episode(0, (event(2, "trade_through", "1"),), cancel=1),
            episode(0, (event(3, "trade_at_level", "3"), event(5, "midpoint", "99"))),
            episode(0, (event(3, "trade_through", "1"),), cancel=3),
            episode(0, ()),
        ),
        declaration(),
    )
    fit = result.trials[0].fit
    assert (fit.fill_probability, fit.fills, fit.right_censored) == (Fraction(1, 3), 1, 2)
    assert (fit.mean_markout_bps, fit.markouts) == (Fraction(-100), 1)


def test_grid_and_chronological_split_preserve_all_trials() -> None:
    result = model.evaluate(
        (
            episode(0, (event(1, "level_cancellation", "2"), event(3, "trade_at_level", "1"))),
            episode(19, (event(21, "trade_through", "1"),)),
            episode(20, (event(23, "trade_through", "1"), event(25, "midpoint", "99")), side="sell"),
        ),
        declaration(model.GridPoint(5, Decimal(0)), model.GridPoint(5, Decimal(1))),
    )
    low, high = result.trials
    assert (low.fit.fill_probability, high.fit.fill_probability, result.split_crossing_episodes) == (
        Fraction(0),
        Fraction(1),
        1,
    )
    assert low.fit.mean_markout_bps is None
    assert high.fit.markouts == 0
    assert low.later.mean_markout_bps == 100


def test_unsupported_horizon_and_empty_split_are_recorded() -> None:
    result = model.evaluate((episode(0, (), cancel=2),), declaration())
    trial = result.trials[0]
    assert (trial.fit.fill_probability, trial.fit.failure, trial.later.failure) == (
        None,
        "insufficient_followup",
        "no_episodes",
    )


def test_rejects_duplicate_grid_points() -> None:
    point = model.GridPoint(5, Decimal(1))
    with pytest.raises(ValueError):
        declaration(point, point)


def test_late_trade_and_stale_midpoint_do_not_count() -> None:
    report = model.evaluate(
        (
            episode(0, (event(6, "trade_through", "1"),)),
            episode(0, (event(2, "trade_at_level", "1"), event(5, "trade_at_level", "2"), event(6, "midpoint", "99"))),
        ),
        declaration(),
    )
    fit = report.trials[0].fit
    assert (fit.fill_probability, fit.mean_markout_bps, fit.markouts) == (Fraction(1, 2), None, 0)
