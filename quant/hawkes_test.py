from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from random import Random

import pytest

from quant import hawkes


def test_rejects_unknown_declaration_field() -> None:
    with pytest.raises(ValueError):
        hawkes.Declaration.from_json(
            {"beta": 1.0, "delay_ms": 1000, "start_ms": 0, "split_ms": 5000, "end_ms": 10000, "extra": 0}
        )


def test_likelihood_accounts_for_ties_and_silence_after_last_event() -> None:
    model = hawkes.Model(1.0, (1.0, 2.0), ((0.2, 0.3), (0.4, 0.5)))
    arrivals = [hawkes.Arrival(1000, "B"), hawkes.Arrival(1000, "A"), hawkes.Arrival(2000, "B")]
    expected = math.log(2) + math.log(1 + 0.5 / math.e) - 9
    expected -= 1.4 * (1 - math.exp(-2)) + 0.6 * (1 - math.exp(-1))
    assert hawkes.log_likelihood(model, arrivals, start_ms=0, end_ms=3000) == pytest.approx(expected)


def test_delayed_recursion_matches_direct_sum_at_cutoffs() -> None:
    rng = Random(32)
    model = hawkes.Model(1.4, (1.0, 2.0), ((0.2, 0.3), (0.4, 0.5)))
    arrivals = [hawkes.Arrival(i, rng.choice(("B", "A"))) for i in sorted(rng.choices(range(5000), k=200))]
    queries = sorted({1000 + event.received_ms for event in arrivals} | {6500})
    for query, feature in zip(queries, hawkes.features(model, arrivals, queries, delay_ms=1000), strict=True):
        buy, sell = [
            base
            + sum(
                weights[event.side == "A"] * math.exp(-model.beta * (query - event.received_ms) / 1000)
                for event in arrivals
                if event.received_ms < query - 1000
            )
            for base, weights in zip(model.baseline, model.excitation, strict=True)
        ]
        assert (feature.buy, feature.sell, feature.imbalance) == pytest.approx((buy, sell, (buy - sell) / (buy + sell)))


def test_fit_recovers_planted_parameters() -> None:
    rng = Random(32)
    model = hawkes.Model(1.5, (0.8, 1.1), ((0.42, 0.13), (0.17, 0.35)))
    events: list[hawkes.Arrival] = []
    time = 0.0
    traces = [0.0, 0.0]
    duration = 8000
    while time < duration:
        upper = sum(
            base + sum(weight * trace for weight, trace in zip(row, traces, strict=True))
            for base, row in zip(model.baseline, model.excitation, strict=True)
        )
        gap = rng.expovariate(upper)
        time += gap
        traces = [trace * math.exp(-model.beta * gap) for trace in traces]
        buy, sell = [
            base + sum(weight * trace for weight, trace in zip(row, traces, strict=True))
            for base, row in zip(model.baseline, model.excitation, strict=True)
        ]
        draw = rng.random() * upper
        if time < duration and draw < buy + sell:
            side = draw >= buy
            events.append(hawkes.Arrival(int(time * 1000), "A" if side else "B"))
            traces[side] += 1
    fitted = hawkes.fit(model.beta, events, start_ms=0, end_ms=duration * 1000)
    assert fitted.baseline == pytest.approx(model.baseline, abs=0.07)
    for row, expected in zip(fitted.excitation, model.excitation, strict=True):
        assert row == pytest.approx(expected, abs=0.07)


def test_evaluation_carries_training_history_without_refitting() -> None:
    declaration = hawkes.Declaration(beta=1.5, delay_ms=1000, start_ms=0, split_ms=6000, end_ms=9000)
    training = [hawkes.Arrival(1000, "B"), hawkes.Arrival(4200, "A"), hawkes.Arrival(5999, "B")]
    evaluation = [hawkes.Arrival(6000, "A"), hawkes.Arrival(8000, "B")]
    model = hawkes.fit(1.5, training, start_ms=0, end_ms=6000)
    report = hawkes.evaluate(declaration, training + evaluation)
    assert report.model == model
    full = hawkes.log_likelihood(model, training + evaluation, start_ms=0, end_ms=9000)
    train = hawkes.log_likelihood(model, training, start_ms=0, end_ms=6000)
    assert report.hawkes_log_likelihood == pytest.approx(full - train)


def test_failed_fit_is_recorded() -> None:
    report = hawkes.evaluate(hawkes.Declaration(beta=1.5, delay_ms=1000, start_ms=0, split_ms=6000, end_ms=9000), [])
    assert report.model is None
    assert report.failure is not None


def test_rejects_unrecognized_aggressor_side() -> None:
    with pytest.raises(ValueError):
        hawkes.Arrival(1000, "unknown")


def test_rejects_unstable_excitation() -> None:
    with pytest.raises(ValueError):
        hawkes.Model(1.0, (1.0, 1.0), ((0.0, 2.0), (0.5, 0.0)))


def test_rejects_unordered_arrivals() -> None:
    model = hawkes.Model(1.0, (1.0, 1.0), ((0.0, 0.0), (0.0, 0.0)))
    with pytest.raises(ValueError):
        list(hawkes.features(model, [hawkes.Arrival(200, "A"), hawkes.Arrival(100, "B")], [2000], delay_ms=1000))


def test_rejects_receipt_delay_below_floor() -> None:
    with pytest.raises(ValueError):
        hawkes.Declaration(beta=1.5, delay_ms=999, start_ms=0, split_ms=6000, end_ms=9000)


@pytest.fixture
def null_input() -> dict[str, object]:
    return {
        "declaration": {"beta": 1.5, "delay_ms": 1000, "start_ms": 0, "split_ms": 6000, "end_ms": 10000},
        "arrivals": [
            {"received_ms": timestamp, "side": side}
            for timestamp, side in [(1000, "B"), (4200, "A"), (5999, "B"), (6000, "A"), (6100, "B"), (6100, "A")]
        ],
        "as_of_ms": [8000],
        "blocked_null": {"blocks": 2, "draws": 1, "seed": 1},
    }


def _run_cli(tmp_path: Path, payload: dict[str, object]) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "input.json"
    path.write_text(json.dumps(payload))
    return subprocess.run(
        [sys.executable, "-m", "quant.hawkes", str(path)], capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize(
    "config",
    [
        {"blocks": 2, "draws": 1, "seed": 1, "extra": 0},
        {"blocks": 3, "draws": 1, "seed": 1},
        {"blocks": 1, "draws": 1, "seed": 1},
        {"blocks": 2, "draws": True, "seed": 1},
        {"blocks": 2, "draws": 1, "seed": -1},
        None,
    ],
)
def test_blocked_null_rejects_invalid_config(tmp_path: Path, null_input: dict[str, object], config: object) -> None:
    null_input["blocked_null"] = config
    assert _run_cli(tmp_path, null_input).returncode == 2


def test_blocked_null_moves_tied_events_and_scores_with_frozen_fit(
    tmp_path: Path, null_input: dict[str, object]
) -> None:
    result = _run_cli(tmp_path, null_input)
    assert result.returncode == 0
    report = json.loads(result.stdout)
    observed, draw = report["trial_ledger"]
    training = [hawkes.Arrival(1000, "B"), hawkes.Arrival(4200, "A"), hawkes.Arrival(5999, "B")]
    model = hawkes.fit(1.5, training, start_ms=0, end_ms=6000)
    permuted = [hawkes.Arrival(8000, "A"), hawkes.Arrival(8100, "B"), hawkes.Arrival(8100, "A")]
    expected = hawkes.log_likelihood(model, training + permuted, start_ms=0, end_ms=10000)
    expected -= hawkes.log_likelihood(model, training, start_ms=0, end_ms=6000)
    assert draw["block_order"] == [1, 0]
    assert float(draw["hawkes_log_likelihood"]) == pytest.approx(expected)
    assert draw["constant_log_likelihood"] == observed["constant_log_likelihood"]
    assert float(report["blocked_null"]["upper_tail_fraction"]) == 0.5


def test_blocked_null_records_every_draw_when_training_fails(tmp_path: Path, null_input: dict[str, object]) -> None:
    null_input["arrivals"] = []
    null_input["blocked_null"] = {"blocks": 2, "draws": 3, "seed": 1}
    result = _run_cli(tmp_path, null_input)
    assert result.returncode == 1
    report = json.loads(result.stdout)
    observed, *draws = report["trial_ledger"]
    assert [draw["draw"] for draw in draws] == [1, 2, 3]
    assert observed["failure"]
    assert all(draw["failure"] == observed["failure"] for draw in draws)
    assert report["blocked_null"]["upper_tail_fraction"] is None
