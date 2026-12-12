from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from decimal import Context, Decimal, DecimalException, localcontext
from typing import Literal


@dataclass(frozen=True)
class Tick:
    time_ms: int
    mid: Decimal
    causal_sigma: Decimal

    def __post_init__(self) -> None:
        _milliseconds(self.time_ms)
        _finite_decimal(self.mid)
        _finite_decimal(self.causal_sigma)
        if self.mid <= 0 or self.causal_sigma < 0:
            raise ValueError("expected a positive mid and nonnegative price-unit sigma per square root second")


@dataclass(frozen=True)
class Cell:
    latency_ms: int
    regime: Literal["low", "high"]
    side: Literal["buy", "sell"]
    standardized_moneyness: Decimal
    expiry_ms: int
    averaging_window_ms: int
    half_spread: Decimal

    def __post_init__(self) -> None:
        for value in (self.latency_ms, self.expiry_ms, self.averaging_window_ms):
            _milliseconds(value)
        if not 0 < self.latency_ms <= self.expiry_ms:
            raise ValueError("expected positive latency no longer than time to expiry")
        if self.averaging_window_ms not in (0, 60_000) or self.expiry_ms < self.averaging_window_ms:
            raise ValueError("expected terminal comparison or a 60-second average whose window has yet to start")
        if self.regime not in ("low", "high") or self.side not in ("buy", "sell"):
            raise ValueError("expected regime low or high and quote side buy or sell")
        _finite_decimal(self.standardized_moneyness)
        _finite_decimal(self.half_spread)
        if not 0 <= self.half_spread <= Decimal("0.5"):
            raise ValueError("expected a probability half spread in [0, 0.5]")


@dataclass(frozen=True)
class Declaration:
    asset: Literal["BTC", "ETH", "SOL"]
    provenance: Literal["synthetic", "exploratory"]
    evaluation_start_ms: int
    max_endpoint_age_ms: int
    high_sigma_threshold: Decimal
    cells: tuple[Cell, ...]

    def __post_init__(self) -> None:
        if self.asset not in ("BTC", "ETH", "SOL") or self.provenance not in ("synthetic", "exploratory"):
            raise ValueError("expected BTC, ETH or SOL and synthetic or exploratory provenance")
        _milliseconds(self.evaluation_start_ms)
        _milliseconds(self.max_endpoint_age_ms)
        _finite_decimal(self.high_sigma_threshold)
        if self.high_sigma_threshold <= 0:
            raise ValueError("expected a positive cutoff for the high volatility regime")
        if (
            not isinstance(self.cells, tuple)
            or not self.cells
            or any(not isinstance(cell, Cell) for cell in self.cells)
            or len(set(self.cells)) != len(self.cells)
        ):
            raise ValueError("expected a nonempty tuple of unique declared cells")


@dataclass(frozen=True)
class Trial:
    cell: Cell
    observations: int
    mean_cost: Decimal | None
    failure: Literal["no_eligible_endpoints", "decimal_range"] | None


@dataclass(frozen=True)
class Report:
    declaration: Declaration
    trials: tuple[Trial, ...]
    underlying: str = field(init=False, default="Hyperliquid (proxy)")
    cost_units: str = field(init=False, default="probability units")
    float_values: tuple[str, ...] = field(init=False, default=())


def _milliseconds(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer milliseconds")


def _finite_decimal(value: Decimal) -> None:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError("expected a finite Decimal")


def _evaluate_cell(ticks: tuple[Tick, ...], times: tuple[int, ...], declaration: Declaration, cell: Cell) -> Trial:
    observations = 0
    total_cost = Decimal(0)
    try:
        with localcontext(Context(prec=50)):
            effective_seconds = (Decimal(cell.expiry_ms) - Decimal(2 * cell.averaging_window_ms) / 3) / 1000
            pi = Decimal("3.141592653589793238462643383279502884197169399375105820974944")
            moneyness = cell.standardized_moneyness
            density_per_root_second = (-moneyness * moneyness / 2).exp() / (2 * pi * effective_seconds).sqrt()
            side = 1 if cell.side == "sell" else -1
            for index, tick in enumerate(ticks):
                if tick.time_ms < declaration.evaluation_start_ms:
                    continue
                target = tick.time_ms + cell.latency_ms
                if target > times[-1]:
                    break
                regime = "high" if tick.causal_sigma >= declaration.high_sigma_threshold else "low"
                if regime != cell.regime:
                    continue
                endpoint = bisect_right(times, target, lo=index + 1) - 1
                if endpoint == index or target - times[endpoint] > declaration.max_endpoint_age_ms:
                    continue
                observations += 1
                if tick.causal_sigma:
                    move = side * (ticks[endpoint].mid - tick.mid)
                    adverse_move = move * density_per_root_second / tick.causal_sigma
                    total_cost += max(Decimal(0), adverse_move - cell.half_spread)
            if observations:
                return Trial(cell, observations, total_cost / observations, None)
    except DecimalException:
        return Trial(cell, observations, None, "decimal_range")
    return Trial(cell, 0, None, "no_eligible_endpoints")


def evaluate(ticks: tuple[Tick, ...], declaration: Declaration) -> Report:
    times = tuple(tick.time_ms for tick in ticks)
    if any(earlier >= later for earlier, later in zip(times, times[1:])):
        raise ValueError("expected strictly increasing tick timestamps from one recording")
    return Report(declaration, tuple(_evaluate_cell(ticks, times, declaration, cell) for cell in declaration.cells))
