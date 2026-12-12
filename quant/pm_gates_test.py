from __future__ import annotations

import pytest

from quant.pm_gates import MARGINS_SECONDS, EntryGateDeclaration, evaluate_entry_gate


@pytest.mark.parametrize("margin_seconds", MARGINS_SECONDS)
@pytest.mark.parametrize("twap_seconds", (0, 60))
def test_margin_boundary_is_inclusive(margin_seconds: int, twap_seconds: int) -> None:
    declaration = EntryGateDeclaration(margin_seconds)
    expires_ms = 300_000
    boundary_ms = expires_ms - (twap_seconds + margin_seconds) * 1_000

    def evaluate(as_of_ms: int) -> tuple[bool, str]:
        decision = evaluate_entry_gate(
            declaration,
            as_of_ms=as_of_ms,
            expires_ms=expires_ms,
            twap_seconds=twap_seconds,
            strike_authoritative_at_ms=60_000,
        )
        return decision.allowed, decision.reason

    assert evaluate(boundary_ms - 1) == (True, "allow")
    assert evaluate(boundary_ms) == (False, "expiry_margin")
    assert evaluate(boundary_ms + 1) == (False, "expiry_margin")


@pytest.mark.parametrize("authoritative_at_ms", (None, 60_002))
def test_completed_opening_window_does_not_make_strike_authoritative(authoritative_at_ms: int | None) -> None:
    assert (
        evaluate_entry_gate(
            EntryGateDeclaration(30),
            as_of_ms=60_001,
            expires_ms=300_000,
            twap_seconds=60,
            strike_authoritative_at_ms=authoritative_at_ms,
        ).reason
        == "strike_not_authoritative"
    )


def test_authoritative_strike_is_usable_at_its_receipt_timestamp() -> None:
    assert evaluate_entry_gate(
        EntryGateDeclaration(30),
        as_of_ms=62_000,
        expires_ms=300_000,
        twap_seconds=60,
        strike_authoritative_at_ms=62_000,
    ).allowed


def test_final_window_reason_takes_precedence() -> None:
    decision = evaluate_entry_gate(
        EntryGateDeclaration(30),
        as_of_ms=240_000,
        expires_ms=300_000,
        twap_seconds=60,
        strike_authoritative_at_ms=None,
    )
    assert (decision.allowed, decision.reason) == (False, "final_window")


def test_declared_margins_have_distinct_reproducible_hashes() -> None:
    assert MARGINS_SECONDS == (30, 60, 120)
    hashes = [EntryGateDeclaration(margin).sha256 for margin in MARGINS_SECONDS]
    assert len(set(hashes)) == 3
    assert hashes[0] == EntryGateDeclaration(30).sha256


def test_undeclared_margin_is_rejected() -> None:
    with pytest.raises(ValueError):
        EntryGateDeclaration(45)


@pytest.mark.parametrize(
    ("as_of_ms", "expires_ms", "twap_seconds", "strike_at_ms"),
    ((-1, 300_000, 60, None), (100_000, 0, 60, None), (100_000, 300_000, 30, None), (100_000, 300_000, 60, -1)),
)
def test_invalid_metadata_is_rejected(
    as_of_ms: int, expires_ms: int, twap_seconds: int, strike_at_ms: int | None
) -> None:
    with pytest.raises(ValueError):
        evaluate_entry_gate(
            EntryGateDeclaration(30),
            as_of_ms=as_of_ms,
            expires_ms=expires_ms,
            twap_seconds=twap_seconds,
            strike_authoritative_at_ms=strike_at_ms,
        )
