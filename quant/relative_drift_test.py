from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import pytest

from quant.relative_drift import (
    RELATIVE_DRIFT_TRIALS,
    RelativeDriftConfig,
    RelativeDriftReport,
    RelativeDriftTrial,
    Snapshot,
    relative_drift,
)

HOUR_MS = 3_600_000


def snapshot(close_ms: int, btc: str = "100", eth: str = "100", sol: str = "100") -> Snapshot:
    return Snapshot(close_ms, Decimal(btc), Decimal(eth), Decimal(sol))


@pytest.mark.parametrize("cutoff_ms", [HOUR_MS, HOUR_MS + 300_001])
def test_rejects_unavailable_or_stale_close(cutoff_ms: int) -> None:
    with pytest.raises(ValueError):
        relative_drift(RelativeDriftConfig("synthetic", cutoff_ms), snapshot(0), snapshot(HOUR_MS))


def test_rejects_wrong_lookup_window() -> None:
    with pytest.raises(ValueError):
        relative_drift(RelativeDriftConfig("synthetic", HOUR_MS + 1), snapshot(300_000), snapshot(HOUR_MS))


@pytest.mark.parametrize("close_ms", [-300_000, 1, True])
def test_rejects_invalid_timestamp(close_ms: int) -> None:
    with pytest.raises(ValueError):
        snapshot(close_ms)


@pytest.mark.parametrize("price", [100.0, Decimal("NaN"), Decimal("0")])
def test_rejects_invalid_price(price: object) -> None:
    with pytest.raises(ValueError):
        Snapshot(0, price, Decimal(100), Decimal(100))  # type: ignore[arg-type]


def test_requires_all_three_prices() -> None:
    with pytest.raises(TypeError):
        Snapshot(0, Decimal(100), Decimal(100))  # type: ignore[call-arg]


def test_rejects_unknown_source_and_invalid_cutoff() -> None:
    with pytest.raises(ValueError):
        RelativeDriftConfig("unlabelled", HOUR_MS + 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RelativeDriftConfig("synthetic", False)


@pytest.mark.parametrize(
    ("schema", "args"),
    [
        (RelativeDriftConfig, ("synthetic", HOUR_MS + 1)),
        (RelativeDriftTrial, ("relative-strength-12x5m-v1-positive", 1, 12)),
        (RelativeDriftReport, (RelativeDriftConfig("synthetic", HOUR_MS + 1), 0, HOUR_MS, ())),
    ],
)
def test_schemas_reject_unknown_fields(schema: type[object], args: tuple[object, ...]) -> None:
    with pytest.raises(TypeError):
        schema(*args, extra=True)  # type: ignore[call-arg]


def test_accounts_for_both_signs_with_exact_centering_and_tied_ranks() -> None:
    assert [(trial.trial_id, trial.sign, trial.lookback_bars) for trial in RELATIVE_DRIFT_TRIALS] == [
        ("relative-strength-12x5m-v1-positive", 1, 12),
        ("relative-strength-12x5m-v1-negative", -1, 12),
    ]
    config = RelativeDriftConfig("candle_proxy", HOUR_MS + 300_000)
    report = relative_drift(config, snapshot(0, "3", "100", "300"), snapshot(HOUR_MS, "4", "90", "270"))

    assert report.config == config
    assert report.trials == RELATIVE_DRIFT_TRIALS
    assert report.float_statistics == ()
    assert [(row.asset, row.rank, row.trailing_return, row.signed_returns) for row in report.assets] == [
        ("BTC", 1, Fraction(1, 3), (Fraction(13, 45), Fraction(-13, 45))),
        ("ETH", 2, Fraction(-1, 10), (Fraction(-13, 90), Fraction(13, 90))),
        ("SOL", 2, Fraction(-1, 10), (Fraction(-13, 90), Fraction(13, 90))),
    ]
    assert all(sum(column) == 0 for column in zip(*(row.signed_returns for row in report.assets), strict=True))
