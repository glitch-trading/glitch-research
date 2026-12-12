from __future__ import annotations

from decimal import Context
from decimal import Decimal as D

import pytest

from quant.polymarket_joint_sizing import Binary, JointConfig, compare


def test_rejects_bankroll_exhaustion() -> None:
    with pytest.raises(ValueError):
        JointConfig(D("100"), D("100"))


def test_rejects_incomplete_joint_law() -> None:
    with pytest.raises(ValueError):
        compare(JointConfig(D("100"), D("50")), (Binary(D(".4"), D(".1"), D("50")),), (D("1"),), D(".4"))


def test_accounts_for_fees_and_all_adverse_loss() -> None:
    result = compare(
        JointConfig(D("100"), D("50")),
        (Binary(D(".4"), D(".1"), D("50")),),
        (D(".4"), D(".6")),
        D(".4"),
    )
    assert abs(result.joint.stakes[0] - D("20")) < D(".0001")
    assert result.joint.all_adverse_loss == result.joint.stakes[0]
    assert result.joint.all_adverse_loss <= D("50")
    assert result.joint.stressed_expected_loss == Context(prec=192).multiply(result.joint.all_adverse_loss, D(".4"))
    assert result.joint == result.independent


def test_perfect_dependence_concentrates_exposure_in_cheaper_binary() -> None:
    result = compare(
        JointConfig(D("100"), D("20")),
        (Binary(D(".4"), D("0"), D("12")), Binary(D(".5"), D("0"), D("20"))),
        (D(".3"), D("0"), D("0"), D(".7")),
        D(".3"),
    )
    assert result.joint.stakes == (D("12"), D("8"))
    assert result.equal_clips.stakes == (D("10"), D("10"))
    assert result.joint.joint_expected_log_growth > result.equal_clips.joint_expected_log_growth


def test_product_law_matches_independent_comparator() -> None:
    result = compare(
        JointConfig(D("100"), D("40")),
        (Binary(D(".5"), D("0"), D("100")),) * 2,
        (D(".16"), D(".24"), D(".24"), D(".36")),
        D(".4"),
    )
    assert result.joint == result.independent
    assert abs(result.joint.stakes[0] - D("19.230769230769")) < D(".0001")
    assert result.joint.all_adverse_loss <= D("40")


def test_rejects_stress_inconsistent_with_marginals() -> None:
    with pytest.raises(ValueError):
        compare(
            JointConfig(D("100"), D("40")),
            (Binary(D(".5"), D("0"), D("100")),) * 2,
            (D(".16"), D(".24"), D(".24"), D(".36")),
            D(".41"),
        )


def test_nine_binaries_share_one_budget() -> None:
    result = compare(
        JointConfig(D("100"), D("9")),
        (Binary(D(".4"), D("0"), D("2")),) + (Binary(D(".5"), D("0"), D("2")),) * 8,
        (D(".5"),) + (D("0"),) * 510 + (D(".5"),),
        D(".5"),
    )
    assert result.joint.stakes[0] == D("2")
    assert result.joint.all_adverse_loss <= D("9")
    assert result.equal_clips.all_adverse_loss == D("9")
