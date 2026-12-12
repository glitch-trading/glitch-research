from __future__ import annotations

import json
from argparse import ArgumentParser
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation, localcontext
from math import erfc, isfinite, sqrt
from pathlib import Path
from statistics import NormalDist
from typing import Literal

from quant._json import fields, json_object, string

Method = Literal["gaussian", "empirical"]
METHODS: tuple[Method, ...] = ("gaussian", "empirical")
TAIL_CUTOFF = 0.1
NORMAL_TAIL = NormalDist().inv_cdf(TAIL_CUTOFF)


@dataclass(frozen=True)
class Declaration:
    asset: str
    price_role: str
    horizon_seconds: int
    evaluation_start: int
    training_samples: int
    embargo_seconds: int
    methods: tuple[Method, ...] = field(init=False, default=METHODS)
    tail_cutoff: float = field(init=False, default=TAIL_CUTOFF)
    up_rule: str = field(init=False, default="settlement > strike")

    def __post_init__(self) -> None:
        if self.asset not in ("BTC", "ETH", "SOL"):
            raise ValueError("expected BTC, ETH or SOL")
        if self.price_role not in ("synthetic", "settlement_proxy"):
            raise ValueError("expected synthetic or settlement_proxy")
        if type(self.horizon_seconds) is not int or self.horizon_seconds not in (300, 900, 3600, 14400):
            raise ValueError("expected a 5m, 15m, 1h or 4h horizon")
        if type(self.training_samples) is not int or self.training_samples < 2:
            raise ValueError("expected at least two training samples")
        _seconds(self.evaluation_start)
        _seconds(self.embargo_seconds)


@dataclass(frozen=True)
class Observation:
    origin: int
    end: int
    spot: Decimal
    strike: Decimal
    settlement: Decimal
    mean: float
    sigma: float

    def __post_init__(self) -> None:
        _seconds(self.origin)
        _seconds(self.end)
        if self.end <= self.origin:
            raise ValueError("expected settlement after forecast origin")
        for price in (self.spot, self.strike, self.settlement):
            if not isinstance(price, Decimal) or not price.is_finite() or price <= 0:
                raise ValueError("expected positive finite Decimal prices")
        _statistic(self.mean)
        if _statistic(self.sigma) <= 0:
            raise ValueError("expected strictly positive forecast sigma")

    def standardized(self, price: Decimal) -> float:
        with localcontext() as context:
            context.prec = 50
            log_move = float(price.ln() - self.spot.ln())
        return _statistic((log_move - self.mean) / self.sigma)


@dataclass(frozen=True)
class Prediction:
    origin: int
    up: bool
    training_count: int
    training_lower_count: int
    training_upper_count: int
    gaussian: float | None
    empirical: float | None
    failure: Literal["insufficient_history"] | None


@dataclass(frozen=True)
class Bucket:
    count: int
    up_count: int
    mean_probability: float | None
    observed_frequency: float | None


@dataclass(frozen=True)
class Trial:
    method: Method
    scored: int
    insufficient_history: int
    brier: float | None
    lower: Bucket
    upper: Bucket


@dataclass(frozen=True)
class Report:
    declaration: Declaration
    trials: tuple[Trial, ...]
    predictions: tuple[Prediction, ...]
    history: Literal["exploratory"] = field(init=False, default="exploratory")
    float_values: str = field(
        init=False,
        default="log moves, forecast means and scales, standardized moves, probabilities, Brier scores and frequencies",
    )
    tail_support: str = field(
        init=False,
        default="non-overlapping training residual counts beyond the standard Gaussian 10th and 90th percentiles",
    )


def _seconds(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer seconds")
    return value


def _statistic(value: object) -> float:
    if not isinstance(value, (float, int)) or isinstance(value, bool):
        raise ValueError("expected a finite statistical value")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError("expected a finite statistical value") from error
    if not isfinite(number):
        raise ValueError("expected a finite statistical value")
    if Decimal.from_float(number) != value:
        raise ValueError("statistical value does not round-trip through float")
    return number


def _price(value: object) -> Decimal:
    try:
        return Decimal(string(value))
    except InvalidOperation as error:
        raise ValueError("expected a decimal price string") from error


def read_input(path: Path) -> tuple[Declaration, tuple[Observation, ...]]:
    raw_declaration, raw_rows = fields(
        json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=json_object), "declaration", "observations"
    )
    asset, role, horizon, start, samples, embargo = fields(
        raw_declaration,
        "asset",
        "price_role",
        "horizon_seconds",
        "evaluation_start",
        "training_samples",
        "embargo_seconds",
    )
    declaration = Declaration(
        string(asset), string(role), _seconds(horizon), _seconds(start), _seconds(samples), _seconds(embargo)
    )
    if not isinstance(raw_rows, list):
        raise ValueError("expected an observations array")
    rows = []
    for raw_row in raw_rows:
        origin, end, spot, strike, settlement, mean, sigma = fields(
            raw_row, "origin", "end", "spot", "strike", "settlement", "mean", "sigma"
        )
        rows.append(
            Observation(
                _seconds(origin),
                _seconds(end),
                _price(spot),
                _price(strike),
                _price(settlement),
                _statistic(mean),
                _statistic(sigma),
            )
        )
    return declaration, tuple(rows)


def empirical_survival(residuals: Sequence[float], threshold: float) -> float:
    if not residuals or not isfinite(threshold) or not all(isfinite(residual) for residual in residuals):
        raise ValueError("expected finite residuals and a finite threshold")
    return sum(residual > threshold for residual in residuals) / len(residuals)


def _bucket(rows: Sequence[tuple[float, bool]]) -> Bucket:
    count = len(rows)
    up_count = sum(up for _, up in rows)
    return Bucket(
        count, up_count, sum(p for p, _ in rows) / count if count else None, up_count / count if count else None
    )


def _score(method: Method, predictions: Sequence[Prediction]) -> Trial:
    pairs = []
    for prediction in predictions:
        probability = prediction.gaussian if method == "gaussian" else prediction.empirical
        if probability is not None:
            pairs.append((probability, prediction.up))
    return Trial(
        method,
        len(pairs),
        len(predictions) - len(pairs),
        sum((p - up) ** 2 for p, up in pairs) / len(pairs) if pairs else None,
        _bucket([pair for pair in pairs if pair[0] < TAIL_CUTOFF]),
        _bucket([pair for pair in pairs if pair[0] > 1 - TAIL_CUTOFF]),
    )


def evaluate(declaration: Declaration, observations: Sequence[Observation]) -> Report:
    if any(left.origin >= right.origin for left, right in zip(observations, observations[1:])):
        raise ValueError("expected strictly increasing forecast origins")
    if any(row.end - row.origin != declaration.horizon_seconds for row in observations):
        raise ValueError("expected every forecast to match the declared horizon")
    ends = tuple(row.end for row in observations)
    predictions = []
    cached_residuals: dict[int, float] = {}
    for row in observations:
        if row.origin < declaration.evaluation_start:
            continue
        cutoff = row.origin - declaration.embargo_seconds
        residuals: list[float] = []
        while len(residuals) < declaration.training_samples:
            candidate = bisect_left(ends, cutoff) - 1
            if candidate < 0:
                break
            history = observations[candidate]
            if candidate not in cached_residuals:
                cached_residuals[candidate] = history.standardized(history.settlement)
            residuals.append(cached_residuals[candidate])
            cutoff = history.origin
        up = row.settlement > row.strike
        lower = sum(residual < NORMAL_TAIL for residual in residuals)
        upper = sum(residual > -NORMAL_TAIL for residual in residuals)
        if len(residuals) < declaration.training_samples:
            predictions.append(
                Prediction(row.origin, up, len(residuals), lower, upper, None, None, "insufficient_history")
            )
            continue
        threshold = row.standardized(row.strike)
        gaussian = erfc(threshold / sqrt(2)) / 2
        empirical = empirical_survival(residuals, threshold)
        predictions.append(Prediction(row.origin, up, len(residuals), lower, upper, gaussian, empirical, None))
    if not predictions:
        raise ValueError("expected at least one evaluation origin")
    return Report(declaration, tuple(_score(method, predictions) for method in declaration.methods), tuple(predictions))


def main() -> None:
    parser = ArgumentParser(description="Compare terminal tail probabilities on local forecast observations.")
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    declaration, rows = read_input(args.input)
    print(json.dumps(asdict(evaluate(declaration, rows)), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
