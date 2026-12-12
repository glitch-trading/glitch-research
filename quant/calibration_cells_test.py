from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, localcontext

import pytest

from quant.calibration_cells import Block, CellConfig, Snapshot, evaluate_cells

DAY = 86_400_000
CONFIG = CellConfig((("BTC", "5m"),), (60_000,), (Decimal("0.5"),), (Decimal("0.01"),), 4, "synthetic")
BLOCK = Block(10 * DAY, 12 * DAY)


def row(index: int, price: str, outcome: int, *, day: int | None = None, distance: str = "0") -> Snapshot:
    expiry = (index if day is None else day) * DAY + 40_000 + index
    return Snapshot(
        str(index),
        str(index),
        "BTC",
        "5m",
        expiry - 30_000,
        expiry,
        expiry + 1,
        Decimal(price),
        Decimal(distance),
        outcome,
        "synthetic",
    )


def history() -> tuple[Snapshot, ...]:
    return (
        row(1, "0.2", 0),
        row(2, "0.3", 1),
        row(3, "0.35", 0),
        row(4, "0.4", 1),
        row(5, "0.6", 0),
        row(6, "0.7", 1),
        row(7, "0.8", 1),
        row(10, "0.25", 0, distance="0.02"),
        row(11, "0.7", 1),
    )


def test_rejects_price_that_cannot_round_trip() -> None:
    with pytest.raises(ValueError):
        replace(row(1, "0.2", 0), price=Decimal("0.1234567890123456789"))


def test_rejects_unknown_declaration_field() -> None:
    with pytest.raises(TypeError):
        replace(CONFIG, undeclared=1)  # type: ignore[call-arg]


def test_counts_clusters_and_pools_empty_and_sparse_cells() -> None:
    rows = history()
    rows = (rows[0], replace(rows[1], event_id=rows[0].event_id), *rows[2:])
    report = evaluate_cells((CONFIG,), (BLOCK,), rows)[0].report
    assert report is not None
    assert len(report.cells) == 8
    assert sorted(cell.effective_sample_size for cell in report.cells) == [0] * 6 + [16 / 6, 3]
    for prediction in report.predictions:
        assert prediction.method == "pooled"
        assert prediction.probability == prediction.pooled_probability
        with localcontext(prec=1100):
            assert prediction.edge == abs(prediction.probability - prediction.price) - prediction.uncertainty


def test_outcome_resolved_at_cutoff_cannot_change_fit() -> None:
    pending = replace(row(8, "0.3", 0), resolved_at_ms=BLOCK.start_ms)
    expected = evaluate_cells((CONFIG,), (BLOCK,), history())
    assert evaluate_cells((CONFIG,), (BLOCK,), (*history(), pending)) == expected


def test_grid_keeps_failed_trials() -> None:
    second = replace(CONFIG, minimum_markets=5)
    future = Block(20 * DAY, 21 * DAY)
    trials = evaluate_cells((CONFIG, second), (BLOCK, future), history())
    assert [trial.failure for trial in trials] == [None, "empty_block", None, "empty_block"]
    assert len({trial.declaration_sha256 for trial in trials}) == 4


def test_duplicate_market_in_a_cell_is_a_failed_trial() -> None:
    rows = history()
    trial = evaluate_cells((CONFIG,), (BLOCK,), (*rows, rows[0]))[0]
    assert trial.failure == "duplicate_market_cell"


def test_dense_cells_partially_pool_and_sparse_cell_stays_pooled() -> None:
    config = replace(CONFIG, distance_edges=(Decimal("0.01"), Decimal("0.02")))
    block = Block(200 * DAY, 201 * DAY)
    rows = tuple(
        row(
            index,
            "0.2" if index % 2 else "0.4",
            int(index % 10 < (8 if index < 60 else 2)),
            distance="0" if index < 60 else "0.01",
        )
        for index in range(1, 120)
    )
    trial = evaluate_cells(
        (config,),
        (block,),
        (
            *rows,
            row(120, "0.3", 1, distance="0.02"),
            row(200, "0.3", 0),
            row(201, "0.3", 1, day=200, distance="0.01"),
            row(202, "0.3", 0, day=200, distance="0.02"),
        ),
    )[0]
    assert trial.report is not None
    high, low, sparse = trial.report.predictions
    assert (high.method, low.method, sparse.method) == ("shrunk", "shrunk", "pooled")
    assert Decimal("0.2") < low.probability < sparse.probability < high.probability < Decimal("0.8")
    assert high.uncertainty > 0


def test_rejects_non_increasing_frozen_edges() -> None:
    with pytest.raises(ValueError):
        replace(CONFIG, expiry_edges_ms=(60_000, 10_000))


def test_source_mismatch_is_retained_and_proxy_is_labeled() -> None:
    proxy = replace(CONFIG, label_source="hyperliquid_proxy")
    rows = tuple(replace(snapshot, label_source="hyperliquid_proxy") for snapshot in history())
    wrong, right = evaluate_cells((CONFIG, proxy), (BLOCK,), rows)
    assert wrong.failure == "label_source_mismatch"
    assert right.report is not None
    assert right.report.label_source == "hyperliquid_proxy"
