from __future__ import annotations

import json
from argparse import ArgumentParser
from dataclasses import asdict, dataclass, field
from decimal import Context, Decimal, DecimalException, Inexact, localcontext
from fractions import Fraction
from math import ceil
from pathlib import Path

from quant._json import fields, json_object, milliseconds, string

DAY_MS = 86_400_000


@dataclass(frozen=True)
class Config:
    training_days: int
    quantile: Decimal

    def __post_init__(self) -> None:
        if not milliseconds(self.training_days):
            raise ValueError("expected positive training_days")
        if not isinstance(self.quantile, Decimal) or not self.quantile.is_finite() or not 0 < self.quantile <= 1:
            raise ValueError("expected a Decimal quantile in (0, 1]")


@dataclass(frozen=True)
class Declaration:
    asset: str
    provenance: str
    split_day: int
    end_day: int
    configs: tuple[Config, ...]

    def __post_init__(self) -> None:
        if self.asset not in ("BTC", "ETH", "SOL"):
            raise ValueError("expected BTC, ETH or SOL")
        if self.provenance not in ("synthetic", "exploratory"):
            raise ValueError("expected synthetic or exploratory provenance")
        if milliseconds(self.split_day) >= milliseconds(self.end_day):
            raise ValueError("expected split_day before exclusive end_day")
        if not self.configs or len(set(self.configs)) != len(self.configs):
            raise ValueError("expected a nonempty grid of unique configs")
        if any(config.training_days > self.split_day for config in self.configs):
            raise ValueError("expected training windows to start on or after Unix epoch day zero")


@dataclass(frozen=True)
class Snapshot:
    time_ms: int
    mark_price: Decimal
    oracle_price: Decimal

    def __post_init__(self) -> None:
        milliseconds(self.time_ms)
        for price in (self.mark_price, self.oracle_price):
            if not isinstance(price, Decimal) or not price.is_finite() or price <= 0:
                raise ValueError("expected positive finite Decimal prices")


@dataclass(frozen=True)
class Coverage:
    covered: int
    observations: int


@dataclass(frozen=True)
class Day:
    day: int
    coverage: Coverage


@dataclass(frozen=True)
class Trial:
    config: Config
    basis_uncertainty: Decimal | None
    training: Coverage | None
    held_out: Coverage | None
    held_out_days: tuple[Day, ...]
    failure: str | None


@dataclass(frozen=True)
class Report:
    declaration: Declaration
    trials: tuple[Trial, ...]
    missing_held_out_days: int
    reference_series: str = field(init=False, default="Hyperliquid oracle price")
    futures_series: str = field(init=False, default="Hyperliquid perpetual mark price (mid proxy)")
    reference_is_internal_proxy: bool = field(init=False, default=True)
    reference_is_settlement_source: bool = field(init=False, default=False)
    method: str = field(
        init=False,
        default="Nearest-rank quantile of absolute quote-price gaps. Days are UTC epoch days. "
        "Coverage is conditional on observed snapshots. Historical records are exploratory.",
    )
    float_values: tuple[str, ...] = field(init=False, default=())


def _coverage(gaps: list[Decimal], allowance: Decimal) -> Coverage:
    return Coverage(sum(gap <= allowance for gap in gaps), len(gaps))


def _trial(config: Config, training: list[Decimal], held_out: dict[int, list[Decimal]]) -> Trial:
    if not training:
        return Trial(config, None, None, None, (), "no_training_observations")
    rank = ceil(Fraction(config.quantile) * len(training))
    allowance = sorted(training)[rank - 1]
    days = tuple(Day(day, _coverage(gaps, allowance)) for day, gaps in held_out.items())
    combined = Coverage(sum(day.coverage.covered for day in days), sum(day.coverage.observations for day in days))
    return Trial(
        config,
        allowance,
        _coverage(training, allowance),
        combined,
        days,
        None if days else "no_held_out_observations",
    )


def evaluate(snapshots: tuple[Snapshot, ...], declaration: Declaration) -> Report:
    if any(left.time_ms >= right.time_ms for left, right in zip(snapshots, snapshots[1:])):
        raise ValueError("expected strictly increasing snapshot timestamps")
    first_day = declaration.split_day - max(config.training_days for config in declaration.configs)
    training: dict[int, list[Decimal]] = {}
    held_out: dict[int, list[Decimal]] = {}
    with localcontext(Context(prec=50)) as context:
        context.traps[Inexact] = True
        for snapshot in snapshots:
            day = snapshot.time_ms // DAY_MS
            if first_day <= day < declaration.end_day:
                gaps = training if day < declaration.split_day else held_out
                gaps.setdefault(day, []).append(abs(snapshot.mark_price - snapshot.oracle_price))
    trials = tuple(
        _trial(
            config,
            [
                gap
                for day, gaps in training.items()
                if day >= declaration.split_day - config.training_days
                for gap in gaps
            ],
            held_out,
        )
        for config in declaration.configs
    )
    return Report(declaration, trials, declaration.end_day - declaration.split_day - len(held_out))


def _config(value: object) -> Config:
    days, quantile = fields(value, "training_days", "quantile")
    return Config(milliseconds(days), Decimal(string(quantile)))


def _snapshot(value: object) -> Snapshot:
    time, mark, oracle = fields(value, "time_ms", "mark_price", "oracle_price")
    return Snapshot(milliseconds(time), Decimal(string(mark)), Decimal(string(oracle)))


def main() -> None:
    parser = ArgumentParser(description="Calibrate and test an offline perpetual basis proxy")
    parser.add_argument("input", type=Path, help="JSON file containing declaration and snapshots")
    args = parser.parse_args()
    try:
        declaration, snapshots = fields(
            json.loads(args.input.read_text(), object_pairs_hook=json_object), "declaration", "snapshots"
        )
        asset, provenance, split, end, configs = fields(
            declaration, "asset", "provenance", "split_day", "end_day", "configs"
        )
        if not isinstance(configs, list) or not isinstance(snapshots, list):
            raise ValueError("expected arrays for configs and snapshots")
        declared = Declaration(
            string(asset), string(provenance), milliseconds(split), milliseconds(end), tuple(map(_config, configs))
        )
        report = evaluate(tuple(map(_snapshot, snapshots)), declared)
    except (OSError, ValueError, DecimalException) as error:
        parser.error(str(error))
    print(json.dumps(asdict(report), default=str, allow_nan=False))


if __name__ == "__main__":
    main()
