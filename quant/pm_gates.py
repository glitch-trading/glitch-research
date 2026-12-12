from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Literal

MARGINS_SECONDS = (30, 60, 120)
Reason = Literal["allow", "expiry_margin", "final_window", "strike_not_authoritative"]


@dataclass(frozen=True)
class EntryGateDeclaration:
    margin_seconds: int

    def __post_init__(self) -> None:
        if type(self.margin_seconds) is not int or self.margin_seconds not in MARGINS_SECONDS:
            raise ValueError(f"expected a margin in seconds from {MARGINS_SECONDS}")

    @property
    def sha256(self) -> str:
        return sha256(f'{{"gate":"entry_expiry_v1","margin_seconds":{self.margin_seconds}}}'.encode()).hexdigest()


@dataclass(frozen=True)
class EntryGateDecision:
    reason: Reason

    @property
    def allowed(self) -> bool:
        return self.reason == "allow"


def evaluate_entry_gate(
    declaration: EntryGateDeclaration,
    *,
    as_of_ms: int,
    expires_ms: int,
    twap_seconds: int,
    strike_authoritative_at_ms: int | None,
) -> EntryGateDecision:
    if type(as_of_ms) is not int or as_of_ms < 0 or type(expires_ms) is not int or expires_ms <= 0:
        raise ValueError("expected a nonnegative observation time and positive expiry in milliseconds")
    if type(twap_seconds) is not int or twap_seconds not in (0, 60):
        raise ValueError("expected a verified averaging window of 0 or 60 seconds")
    if strike_authoritative_at_ms is not None and (
        type(strike_authoritative_at_ms) is not int or strike_authoritative_at_ms < 0
    ):
        raise ValueError("expected a nonnegative strike receipt time in milliseconds or None")

    remaining_ms = expires_ms - as_of_ms
    if remaining_ms <= twap_seconds * 1_000:
        return EntryGateDecision("final_window")
    if remaining_ms <= (twap_seconds + declaration.margin_seconds) * 1_000:
        return EntryGateDecision("expiry_margin")
    if strike_authoritative_at_ms is None or strike_authoritative_at_ms > as_of_ms:
        return EntryGateDecision("strike_not_authoritative")
    return EntryGateDecision("allow")
