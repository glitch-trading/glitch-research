from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from hashlib import sha256
from itertools import product
from json import dumps
from math import fsum, isfinite, log, log1p, sqrt
from typing import ClassVar, Literal

import numpy as np
from scipy.special import expit  # type: ignore[import-untyped]

from quant.calibration import FloatArray, LabelSource, Observation, Scores, fit_platt

_DAY_MS = 86_400_000
_INTERVAL_MS = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
_MARKETS = frozenset(product(("BTC", "ETH", "SOL"), _INTERVAL_MS))
_SOURCES = ("synthetic", "hyperliquid_proxy")

type CellKey = tuple[str, str, int, int, int]
type Method = Literal["pooled", "shrunk"]
type Failure = Literal[
    "empty_block", "label_source_mismatch", "inconsistent_market", "duplicate_market_cell", "fit_failed"
]


def _probability(price: Decimal) -> float:
    if type(price) is not Decimal or not price.is_finite() or not 0 < price < 1:
        raise ValueError("expected a Decimal price strictly between zero and one")
    value = float(price)
    if not 0 < value < 1 or Decimal(str(value)) != price:
        raise ValueError("expected a price that round-trips through the shortest binary64 decimal")
    return value


def _decimal(value: float) -> Decimal:
    if not isfinite(value):
        raise ArithmeticError("expected a finite statistical estimate")
    result = Decimal.from_float(value)
    if float(result) != value:
        raise ArithmeticError("expected an exact binary64 round trip")
    return result


@dataclass(frozen=True)
class Block:
    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if type(self.start_ms) is not int or type(self.end_ms) is not int or not 0 < self.start_ms < self.end_ms:
            raise ValueError("expected increasing positive block timestamps in milliseconds")


def _increasing[Edge: (int, Decimal)](edges: tuple[Edge, ...]) -> bool:
    return all(left < right for left, right in zip(edges, edges[1:], strict=False))


@dataclass(frozen=True)
class CellConfig:
    markets: tuple[tuple[str, str], ...]
    expiry_edges_ms: tuple[int, ...]
    price_edges: tuple[Decimal, ...]
    distance_edges: tuple[Decimal, ...]
    minimum_markets: int
    label_source: LabelSource

    def __post_init__(self) -> None:
        if (
            type(self.markets) is not tuple
            or not self.markets
            or any(type(market) is not tuple or market not in _MARKETS for market in self.markets)
            or len(set(self.markets)) != len(self.markets)
        ):
            raise ValueError("expected unique BTC, ETH or SOL markets with 5m, 15m, 1h or 4h intervals")
        if type(self.minimum_markets) is not int or self.minimum_markets < 2:
            raise ValueError("expected a declared minimum of at least two resolved markets per cell")
        if self.label_source not in _SOURCES:
            raise ValueError("expected synthetic or explicitly proxy-labelled data")
        if (
            type(self.expiry_edges_ms) is not tuple
            or any(type(edge) is not int or edge <= 0 for edge in self.expiry_edges_ms)
            or not _increasing(self.expiry_edges_ms)
        ):
            raise ValueError("expected increasing positive expiry edges in milliseconds")
        if (
            type(self.price_edges) is not tuple
            or any(type(edge) is not Decimal or not edge.is_finite() or not 0 < edge < 1 for edge in self.price_edges)
            or not _increasing(self.price_edges)
        ):
            raise ValueError("expected increasing Decimal price edges strictly between zero and one")
        if (
            type(self.distance_edges) is not tuple
            or any(type(edge) is not Decimal or not edge.is_finite() or edge <= 0 for edge in self.distance_edges)
            or not _increasing(self.distance_edges)
        ):
            raise ValueError("expected increasing positive Decimal fractional distance edges")

    def cell(self, row: Snapshot) -> CellKey:
        return (
            row.asset,
            row.interval,
            bisect_right(self.expiry_edges_ms, row.expiry_at_ms - row.forecast_at_ms),
            bisect_right(self.price_edges, row.price),
            bisect_right(self.distance_edges, row.distance),
        )


@dataclass(frozen=True)
class Snapshot:
    market_id: str
    event_id: str
    asset: str
    interval: str
    forecast_at_ms: int
    expiry_at_ms: int
    resolved_at_ms: int
    price: Decimal
    distance: Decimal
    outcome: int
    label_source: LabelSource

    def __post_init__(self) -> None:
        if any(type(value) is not str or not value.strip() for value in (self.market_id, self.event_id)):
            raise ValueError("expected nonempty market and event IDs")
        if type(self.asset) is not str or type(self.interval) is not str or (self.asset, self.interval) not in _MARKETS:
            raise ValueError("expected BTC, ETH or SOL and a 5m, 15m, 1h or 4h interval")
        if (
            any(type(value) is not int for value in (self.forecast_at_ms, self.expiry_at_ms, self.resolved_at_ms))
            or not 0 <= self.forecast_at_ms < self.expiry_at_ms <= self.resolved_at_ms
            or self.expiry_at_ms - self.forecast_at_ms > _INTERVAL_MS[self.interval]
        ):
            raise ValueError("expected an in-contract forecast followed by expiry and resolution in milliseconds")
        _probability(self.price)
        if type(self.distance) is not Decimal or not self.distance.is_finite() or self.distance < 0:
            raise ValueError("expected a finite nonnegative Decimal fractional distance to strike")
        if type(self.outcome) is not int or self.outcome not in (0, 1):
            raise ValueError("expected a binary integer outcome")
        if self.label_source not in _SOURCES:
            raise ValueError("expected synthetic or explicitly proxy-labelled data")


@dataclass(frozen=True)
class CellResult:
    key: CellKey
    effective_sample_size: float
    method: Method


@dataclass(frozen=True)
class Prediction:
    market_id: str
    forecast_at_ms: int
    cell: CellKey
    method: Method
    price: Decimal
    pooled_probability: Decimal
    probability: Decimal
    uncertainty: Decimal
    edge: Decimal


@dataclass(frozen=True)
class CellReport:
    label_source: LabelSource
    cells: tuple[CellResult, ...]
    predictions: tuple[Prediction, ...]
    raw: Scores
    pooled: Scores
    calibrated: Scores
    history: Literal["exploratory"] = field(init=False, default="exploratory")
    float_fields: ClassVar[tuple[str, ...]] = (
        "cells.effective_sample_size",
        "raw.brier",
        "raw.log_loss",
        "pooled.brier",
        "pooled.log_loss",
        "calibrated.brier",
        "calibrated.log_loss",
    )


@dataclass(frozen=True)
class CellTrial:
    declaration_sha256: str
    config: CellConfig
    block: Block
    report: CellReport | None
    failure: Failure | None


@dataclass(frozen=True)
class _Estimate:
    coefficients: FloatArray
    covariance: FloatArray


def _effective_size(rows: list[Snapshot]) -> float:
    if not rows:
        return 0.0
    groups = (
        Counter(row.market_id for row in rows),
        Counter(row.event_id for row in rows),
        Counter(row.expiry_at_ms // _DAY_MS for row in rows),
    )
    return len(rows) ** 2 / max(sum(count**2 for count in group.values()) for group in groups)


def _fit(rows: list[Snapshot], effective_size: float) -> _Estimate | None:
    observations = tuple(
        Observation(_probability(row.price), row.outcome, row.forecast_at_ms, row.resolved_at_ms, row.label_source)
        for row in rows
    )
    result = fit_platt(observations)
    if result is None:
        return None
    coefficients, information = result
    return _Estimate(coefficients, np.linalg.inv(information * effective_size))


def _shrink(parent: _Estimate, estimates: dict[CellKey, _Estimate]) -> dict[CellKey, _Estimate]:
    if len(estimates) < 2:
        return {}
    second_moment = np.mean(
        [(fit.coefficients - parent.coefficients) ** 2 - np.diag(fit.covariance) for fit in estimates.values()],
        axis=0,
    )
    prior = np.diag(np.maximum(second_moment, 0.0))
    if not prior.any():
        return {}
    result: dict[CellKey, _Estimate] = {}
    for key, fit in estimates.items():
        gain = np.linalg.solve(fit.covariance + prior, prior).T
        result[key] = _Estimate(
            parent.coefficients + gain @ (fit.coefficients - parent.coefficients),
            prior - gain @ prior + parent.covariance,
        )
    return result


def _predict(fit: _Estimate, features: FloatArray) -> float:
    return float(np.clip(expit(features @ fit.coefficients), np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)))


def _prediction(row: Snapshot, key: CellKey, parent: _Estimate, fit: _Estimate, method: Method) -> Prediction:
    price = _probability(row.price)
    features = np.array([log(price) - log1p(-price), 1.0])
    probability = _predict(fit, features)
    derivative = probability * (1 - probability)
    sd = min(1.0, derivative * sqrt(max(0.0, float(features @ fit.covariance @ features))))
    calibrated = _decimal(probability)
    uncertainty = _decimal(sd)
    with localcontext(prec=1100):
        edge = abs(calibrated - row.price) - uncertainty
    return Prediction(
        row.market_id,
        row.forecast_at_ms,
        key,
        method,
        row.price,
        _decimal(_predict(parent, features)),
        calibrated,
        uncertainty,
        edge,
    )


def _scores(values: tuple[float, ...], rows: list[Snapshot]) -> Scores:
    pairs = tuple(zip(values, rows, strict=True))
    return Scores(
        fsum((p - row.outcome) ** 2 for p, row in pairs) / len(rows),
        -fsum(log(max(p if row.outcome else 1 - p, 1e-6)) for p, row in pairs) / len(rows),
    )


def _evaluate(config: CellConfig, block: Block, snapshots: tuple[Snapshot, ...], key: str) -> CellTrial:
    def failure(reason: Failure) -> CellTrial:
        return CellTrial(key, config, block, None, reason)

    selected = [row for row in snapshots if (row.asset, row.interval) in config.markets]
    earlier = [row for row in selected if row.resolved_at_ms < block.start_ms]
    later = [row for row in selected if block.start_ms <= row.forecast_at_ms < block.end_ms]
    if not earlier or not later:
        return failure("empty_block")
    if any(row.label_source != config.label_source for row in (*earlier, *later)):
        return failure("label_source_mismatch")

    identities: dict[str, tuple[str, str, str, int, int, int]] = {}
    seen: set[tuple[str, CellKey]] = set()
    for row in (*earlier, *later):
        identity = (row.asset, row.interval, row.event_id, row.expiry_at_ms, row.resolved_at_ms, row.outcome)
        if identities.setdefault(row.market_id, identity) != identity:
            return failure("inconsistent_market")
        pair = (row.market_id, config.cell(row))
        if pair in seen:
            return failure("duplicate_market_cell")
        seen.add(pair)

    parent = _fit(earlier, _effective_size(earlier))
    if parent is None:
        return failure("fit_failed")
    training: dict[CellKey, list[Snapshot]] = defaultdict(list)
    for row in earlier:
        training[config.cell(row)].append(row)

    sizes = {cell: _effective_size(rows) for cell, rows in training.items()}
    estimates: dict[CellKey, _Estimate] = {}
    for cell, rows in training.items():
        if len(rows) >= config.minimum_markets:
            fit = _fit(rows, sizes[cell])
            if fit is None:
                return failure("fit_failed")
            estimates[cell] = fit
    shrunk = _shrink(parent, estimates)
    cells = tuple(
        CellResult(cell, sizes.get(cell, 0.0), "shrunk" if cell in shrunk else "pooled")
        for (asset, interval), expiry, price, distance in product(
            config.markets,
            range(len(config.expiry_edges_ms) + 1),
            range(len(config.price_edges) + 1),
            range(len(config.distance_edges) + 1),
        )
        for cell in ((asset, interval, expiry, price, distance),)
    )
    predictions = tuple(
        _prediction(row, cell, parent, shrunk.get(cell, parent), "shrunk" if cell in shrunk else "pooled")
        for row in later
        for cell in (config.cell(row),)
    )
    report = CellReport(
        config.label_source,
        cells,
        predictions,
        _scores(tuple(_probability(row.price) for row in later), later),
        _scores(tuple(float(prediction.pooled_probability) for prediction in predictions), later),
        _scores(tuple(float(prediction.probability) for prediction in predictions), later),
    )
    return CellTrial(key, config, block, report, None)


def evaluate_cells(
    configs: tuple[CellConfig, ...], blocks: tuple[Block, ...], snapshots: tuple[Snapshot, ...]
) -> tuple[CellTrial, ...]:
    if type(configs) is not tuple or not configs or len(set(configs)) != len(configs):
        raise ValueError("expected a nonempty immutable grid of distinct cell configurations")
    if (
        type(blocks) is not tuple
        or not blocks
        or any(left.end_ms > right.start_ms for left, right in zip(blocks, blocks[1:], strict=False))
    ):
        raise ValueError("expected nonempty, ordered, nonoverlapping evaluation blocks")
    if type(snapshots) is not tuple:
        raise ValueError("expected immutable snapshot inputs")
    declarations = tuple(
        (
            config,
            block,
            sha256(
                dumps(
                    (
                        "cell_calibration_v1",
                        config.markets,
                        config.expiry_edges_ms,
                        tuple(edge.as_integer_ratio() for edge in config.price_edges),
                        tuple(edge.as_integer_ratio() for edge in config.distance_edges),
                        config.minimum_markets,
                        config.label_source,
                        block.start_ms,
                        block.end_ms,
                    )
                ).encode()
            ).hexdigest(),
        )
        for config, block in product(configs, blocks)
    )
    trials: list[CellTrial] = []
    for config, block, key in declarations:
        try:
            trial = _evaluate(config, block, snapshots, key)
        except (ArithmeticError, np.linalg.LinAlgError):
            trial = CellTrial(key, config, block, None, "fit_failed")
        trials.append(trial)
    return tuple(trials)
