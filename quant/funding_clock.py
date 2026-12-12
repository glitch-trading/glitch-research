from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final, Literal


_HOUR_MS = 3_600_000
_WINDOW_MS = 300_000


@dataclass(frozen=True)
class FundingClockTrial:
    trial_id: str
    phase: Literal["pre", "post"]
    sign: Literal[1, -1]


FUNDING_CLOCK_TRIALS: Final = (
    FundingClockTrial("funding-clock-pre-5m-v1-positive", "pre", 1),
    FundingClockTrial("funding-clock-pre-5m-v1-negative", "pre", -1),
    FundingClockTrial("funding-clock-post-5m-v1-positive", "post", 1),
    FundingClockTrial("funding-clock-post-5m-v1-negative", "post", -1),
)


@dataclass(frozen=True)
class FundingClockReport:
    cutoff_ms: int
    trials: tuple[FundingClockTrial, ...]
    values: tuple[int, ...]
    float_statistics: tuple[()] = field(init=False, default=())


def funding_clock(cutoff_ms: int) -> FundingClockReport:
    if type(cutoff_ms) is not int or cutoff_ms <= 0:
        raise ValueError("expected a positive UTC decision cutoff in milliseconds")

    elapsed_ms = cutoff_ms % _HOUR_MS
    active = {"pre": elapsed_ms >= _HOUR_MS - _WINDOW_MS, "post": elapsed_ms < _WINDOW_MS}
    values = tuple(trial.sign * int(active[trial.phase]) for trial in FUNDING_CLOCK_TRIALS)
    return FundingClockReport(cutoff_ms, FUNDING_CLOCK_TRIALS, values)
