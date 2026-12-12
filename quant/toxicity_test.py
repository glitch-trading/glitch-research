from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction

import pytest

from quant.toxicity import (
    Declaration,
    Provenance,
    Trade,
    Window,
    bucket_scores,
    evaluate,
)

D = Decimal


def declaration() -> Declaration:
    return Declaration(
        bucket_size=D("10"),
        rolling_buckets=2,
        trailing_windows=2,
        window_ms=100,
        evaluation_start_ms=300,
        sign_source="feed_taker",
        price_source="reference",
    )


def test_split_trade_and_carry_partial_bucket() -> None:
    trades = (Trade(1, D("14"), D(1)), Trade(2, D("15"), D(0)), Trade(3, D(1), D(1)))
    assert tuple(bucket_scores(declaration(), trades)) == (
        (2, Fraction(3, 5)),
        (3, Fraction(1, 2)),
    )


def test_multiple_bucket_completions_keep_receipt_order() -> None:
    trades = (Trade(1, D(21), D(1)), Trade(1, D(19), D(0)))
    assert tuple(bucket_scores(declaration(), trades)) == (
        (1, Fraction(1)),
        (1, Fraction(9, 10)),
        (1, Fraction(9, 10)),
    )


def test_reject_fractional_sign_in_exact_feed() -> None:
    with pytest.raises(ValueError):
        tuple(bucket_scores(declaration(), (Trade(1, D(20), D("0.5")),)))


def test_bulk_classification_is_inferred() -> None:
    config = replace(declaration(), sign_source="bulk_classification")
    assert tuple(bucket_scores(config, (Trade(1, D(20), D("0.5")),))) == ((1, Fraction(0)),)
    assert evaluate(config, ()).provenance == Provenance("bulk_classification", "inferred")


def test_reject_reordered_trades() -> None:
    with pytest.raises(ValueError):
        tuple(bucket_scores(declaration(), (Trade(2, D(1), D(1)), Trade(1, D(1), D(0)))))


def windows() -> tuple[Window, ...]:
    return (
        Window(0, (Trade(1, D(10), D(1)), Trade(2, D(10), D(0))), (D(100), D(100)), 1),
        Window(100, (Trade(101, D(5), D(1)), Trade(102, D(5), D(0))), (D(100), D(100)), 1),
        Window(200, (Trade(201, D(5), D(1)), Trade(202, D(5), D(0))), (D(100), D(100)), 1),
        Window(300, (Trade(300, D(20), D(1)),), (D(100), D(110)), -1),
        Window(400, (), (D(110), D(121)), 1),
        Window(500, (), (D(121), D(121)), 1),
    )


def test_trailing_threshold_and_both_baselines_share_next_window_targets() -> None:
    report = evaluate(declaration(), windows())
    assert report.sample == "exploratory"
    assert report.float_fields == ()
    assert tuple(row.feature for row in report.absolute_return) == ("vpin", "trade_count", "realized_variance")
    assert all(row.unfiltered_count == 2 for row in report.absolute_return)
    vpin, intensity, variance = report.absolute_return
    assert (vpin.skipped_count, intensity.skipped_count, variance.skipped_count) == (1, 0, 1)
    assert vpin.skipped_mean == Fraction(1, 10)
    assert vpin.kept_mean == 0
    assert vpin.unfiltered_mean == Fraction(1, 20)
    assert report.signed_markout[0].skipped_mean == Fraction(-1, 10)


def test_requires_both_baselines_in_report() -> None:
    report = evaluate(declaration(), ())
    with pytest.raises(ValueError):
        replace(report, absolute_return=report.absolute_return[:1])


def test_insufficient_data_is_recorded_for_every_trial() -> None:
    report = evaluate(declaration(), ())
    assert [row.status for row in report.absolute_return + report.signed_markout] == ["insufficient_data"] * 6


def test_reject_receipt_at_window_end() -> None:
    rows = (replace(windows()[0], trades=(Trade(100, D(1), D(1)),)),)
    with pytest.raises(ValueError):
        evaluate(declaration(), rows)


def test_reject_missing_clock_window() -> None:
    with pytest.raises(ValueError):
        evaluate(declaration(), (windows()[0], windows()[2]))


def test_reject_unlinked_prices() -> None:
    rows = (windows()[0], replace(windows()[1], prices=(D(99), D(100))))
    with pytest.raises(ValueError):
        evaluate(declaration(), rows)


def test_unknown_declaration_and_report_fields_are_rejected() -> None:
    config = declaration()
    report = evaluate(config, ())
    with pytest.raises(TypeError):
        replace(config, trail_windows=2)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        replace(report, baselines=())  # type: ignore[call-arg]


def test_bucket_accounting_is_independent_of_decimal_context() -> None:
    with localcontext(prec=2):
        config = replace(declaration(), bucket_size=D("0.001"), rolling_buckets=1)
        trades = (Trade(1, D("0.0009999"), D(1)), Trade(2, D("0.0000001"), D(0)))
        assert tuple(bucket_scores(config, trades)) == ((2, Fraction(4999, 5000)),)
