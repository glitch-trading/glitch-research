from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from itertools import groupby
from math import exp, expm1, hypot, isfinite, log
from pathlib import Path
from random import Random

from quant._json import fields, json_object, milliseconds, string

type Pair = tuple[float, float]
type Row = tuple[float, float, float]


def _positive_number(value: object) -> float:
    if type(value) not in (int, float) or not isinstance(value, (int, float)) or not 0 < value <= sys.float_info.max:
        raise ValueError("expected a positive finite number")
    return float(value)


def _delay(value: object) -> int:
    delay = milliseconds(value)
    if delay < 1000:
        raise ValueError("expected a receipt delay of at least 1000 ms")
    return delay


@dataclass(frozen=True, slots=True, kw_only=True)
class Declaration:
    beta: float
    delay_ms: int
    start_ms: int
    split_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        _positive_number(self.beta)
        _delay(self.delay_ms)
        if not milliseconds(self.start_ms) < milliseconds(self.split_ms) < milliseconds(self.end_ms):
            raise ValueError("expected ordered start, split and end timestamps")

    @classmethod
    def from_json(cls, value: object) -> Declaration:
        beta, delay, start, split, end = fields(value, "beta", "delay_ms", "start_ms", "split_ms", "end_ms")
        return cls(
            beta=_positive_number(beta),
            delay_ms=_delay(delay),
            start_ms=milliseconds(start),
            split_ms=milliseconds(split),
            end_ms=milliseconds(end),
        )


@dataclass(frozen=True, slots=True)
class Arrival:
    received_ms: int
    side: str

    def __post_init__(self) -> None:
        milliseconds(self.received_ms)
        if self.side not in ("B", "A"):
            raise ValueError("expected aggressor side B or A")


@dataclass(frozen=True, slots=True)
class Model:
    beta: float
    baseline: Pair
    excitation: tuple[Pair, Pair]

    def __post_init__(self) -> None:
        _positive_number(self.beta)
        for rate in self.baseline:
            _positive_number(rate)
        if any(not isfinite(weight) or weight < 0 for row in self.excitation for weight in row):
            raise ValueError("expected finite nonnegative excitation")
        (bb, ba), (ab, aa) = self.excitation
        radius = (bb / 2 + aa / 2) + hypot((bb - aa) / 2, (ba**0.5) * (ab**0.5))
        if radius >= self.beta:
            raise ValueError("expected spectral radius below beta")


@dataclass(frozen=True, slots=True)
class Feature:
    buy: float
    sell: float

    @property
    def imbalance(self) -> float:
        return (self.buy - self.sell) / (self.buy + self.sell)


def _ordered(arrivals: Iterable[Arrival]) -> Iterator[Arrival]:
    previous = -1
    for event in arrivals:
        if event.received_ms < previous:
            raise ValueError("expected arrivals in receipt order")
        previous = event.received_ms
        yield event


def _elapsed(previous_ms: int, current_ms: int) -> float:
    return (current_ms - previous_ms) / 1000


@dataclass(slots=True)
class _Trace:
    beta: float
    time_ms: int
    buy: float = 0.0
    sell: float = 0.0

    def advance(self, time_ms: int) -> Pair:
        exponent = -self.beta * _elapsed(self.time_ms, time_ms)
        integral = -expm1(exponent) / self.beta
        exposures = self.buy * integral, self.sell * integral
        decay = exp(exponent)
        self.buy *= decay
        self.sell *= decay
        self.time_ms = time_ms
        return exposures

    def add(self, event: Arrival) -> None:
        if event.side == "B":
            self.buy += 1
        else:
            self.sell += 1


def features(model: Model, arrivals: Iterable[Arrival], as_of_ms: Iterable[int], *, delay_ms: int) -> Iterator[Feature]:
    delay = _delay(delay_ms)
    events = _ordered(arrivals)
    next_event = next(events, None)
    trace = _Trace(model.beta, 0)
    previous = -1
    for timestamp in as_of_ms:
        if milliseconds(timestamp) < previous:
            raise ValueError("expected feature queries in timestamp order")
        previous = timestamp
        while next_event is not None and next_event.received_ms < timestamp - delay:
            trace.advance(next_event.received_ms)
            trace.add(next_event)
            next_event = next(events, None)
        decay = exp(-model.beta * _elapsed(trace.time_ms, timestamp))
        (bb, ba), (ab, aa) = model.excitation
        yield Feature(
            model.baseline[0] + bb * (decay * trace.buy) + ba * (decay * trace.sell),
            model.baseline[1] + ab * (decay * trace.buy) + aa * (decay * trace.sell),
        )


@dataclass(slots=True)
class _Block:
    exposure: Row
    rows: tuple[list[Row], list[Row]]


def _block(trace: _Trace, arrivals: Iterable[Arrival], end_ms: int) -> _Block:
    duration = _elapsed(trace.time_ms, end_ms)
    if duration <= 0:
        raise ValueError("expected a positive observation duration")
    buy: list[Row] = []
    sell: list[Row] = []
    buy_exposure = sell_exposure = 0.0
    for timestamp, group in groupby(_ordered(arrivals), key=lambda event: event.received_ms):
        if not trace.time_ms <= timestamp < end_ms:
            raise ValueError("expected arrivals within the half-open observation block")
        buy_segment, sell_segment = trace.advance(timestamp)
        buy_exposure += buy_segment
        sell_exposure += sell_segment
        row = (1.0, trace.buy, trace.sell)
        for event in group:
            (buy if event.side == "B" else sell).append(row)
            trace.add(event)
    buy_tail, sell_tail = trace.advance(end_ms)
    return _Block((duration, buy_exposure + buy_tail, sell_exposure + sell_tail), (buy, sell))


def _dot(left: Row, right: Row) -> float:
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2]


def _score(model: Model, block: _Block) -> float:
    score = 0.0
    for baseline, (buy_weight, sell_weight), rows in zip(model.baseline, model.excitation, block.rows, strict=True):
        coefficients = (baseline, buy_weight, sell_weight)
        score += sum(log(_dot(coefficients, row)) for row in rows) - _dot(coefficients, block.exposure)
    return score


def log_likelihood(model: Model, arrivals: Iterable[Arrival], *, start_ms: int, end_ms: int) -> float:
    trace = _Trace(model.beta, milliseconds(start_ms))
    return _score(model, _block(trace, arrivals, milliseconds(end_ms)))


class FitError(ValueError):
    pass


def _fit_row(beta: float, exposure: Row, rows: list[Row]) -> Row:
    if not rows or min(exposure) <= 0:
        raise FitError("expected both sides in the training block")
    coefficients: Row = (len(rows) / exposure[0], beta / 10, beta / 10)
    previous = float("-inf")
    for _ in range(2000):
        likelihood = -_dot(coefficients, exposure)
        base_sum = buy_sum = sell_sum = 0.0
        for row in rows:
            rate = _dot(coefficients, row)
            likelihood += log(rate)
            base_sum += 1 / rate
            buy_sum += row[1] / rate
            sell_sum += row[2] / rate
        if abs(likelihood - previous) <= 1e-10 * len(rows):
            return coefficients
        previous = likelihood
        coefficients = (
            coefficients[0] * base_sum / exposure[0],
            coefficients[1] * buy_sum / exposure[1],
            coefficients[2] * sell_sum / exposure[2],
        )
    raise FitError("fixed-decay fit did not converge")


def _fit(beta: float, training: _Block) -> Model:
    buy = _fit_row(beta, training.exposure, training.rows[0])
    sell = _fit_row(beta, training.exposure, training.rows[1])
    try:
        return Model(beta, (buy[0], sell[0]), ((buy[1], buy[2]), (sell[1], sell[2])))
    except ValueError as exc:
        raise FitError(str(exc)) from exc


def fit(beta: float, arrivals: Iterable[Arrival], *, start_ms: int, end_ms: int) -> Model:
    rate = _positive_number(beta)
    return _fit(rate, _block(_Trace(rate, milliseconds(start_ms)), arrivals, milliseconds(end_ms)))


@dataclass(frozen=True, slots=True)
class Trial:
    declaration: Declaration
    model: Model | None
    hawkes_log_likelihood: float | None
    constant_log_likelihood: float | None
    failure: str | None


@dataclass(frozen=True, slots=True)
class BlockedNull:
    blocks: int
    draws: int
    seed: int

    @classmethod
    def from_json(cls, value: object, declaration: Declaration) -> BlockedNull:
        blocks, draws, seed = map(milliseconds, fields(value, "blocks", "draws", "seed"))
        if not 2 <= blocks <= 1000 or (declaration.end_ms - declaration.split_ms) % blocks:
            raise ValueError("expected 2 to 1000 equal-duration blocks that partition the evaluation interval")
        if not 1 <= draws <= 999:
            raise ValueError("expected 1 to 999 blocked permutation draws")
        return cls(blocks, draws, seed)


@dataclass(frozen=True, slots=True)
class NullDraw:
    block_order: list[int]
    score: float | None
    failure: str | None


def evaluate(declaration: Declaration, arrivals: Iterable[Arrival]) -> Trial:
    training_events: list[Arrival] = []
    evaluation_events: list[Arrival] = []
    for event in _ordered(arrivals):
        (training_events if event.received_ms < declaration.split_ms else evaluation_events).append(event)
    trace = _Trace(declaration.beta, declaration.start_ms)
    training = _block(trace, training_events, declaration.split_ms)
    evaluation = _block(trace, evaluation_events, declaration.end_ms)
    try:
        model = _fit(declaration.beta, training)
    except FitError as exc:
        return Trial(declaration, None, None, None, str(exc))
    duration = training.exposure[0]
    constant = Model(
        declaration.beta, (len(training.rows[0]) / duration, len(training.rows[1]) / duration), ((0, 0), (0, 0))
    )
    return Trial(declaration, model, _score(model, evaluation), _score(constant, evaluation), None)


def _blocked_draws(trial: Trial, arrivals: list[Arrival], config: BlockedNull) -> Iterator[NullDraw]:
    declaration = trial.declaration
    width = (declaration.end_ms - declaration.split_ms) // config.blocks
    blocks: list[list[Arrival]] = [[] for _ in range(config.blocks)]
    trace = _Trace(declaration.beta, declaration.start_ms)
    _block(trace, (event for event in arrivals if event.received_ms < declaration.split_ms), declaration.split_ms)
    for event in arrivals:
        if event.received_ms >= declaration.split_ms:
            blocks[(event.received_ms - declaration.split_ms) // width].append(event)
    rng = Random(config.seed)
    for _ in range(config.draws):
        order = list(range(config.blocks))
        rng.shuffle(order)
        if trial.model is None:
            yield NullDraw(order, None, trial.failure)
            continue
        permuted = (
            Arrival(event.received_ms + (destination - source) * width, event.side)
            for destination, source in enumerate(order)
            for event in blocks[source]
        )
        try:
            score = _score(trial.model, _block(replace(trace), permuted, declaration.end_ms))
        except (ValueError, OverflowError) as exc:
            yield NullDraw(order, None, str(exc))
            continue
        if not isfinite(score):
            yield NullDraw(order, None, "expected finite permuted log likelihood")
            continue
        yield NullDraw(order, score, None)


def _decimal_text(value: float) -> str:
    converted = Decimal(repr(float(value)))
    if not converted.is_finite() or float(converted) != value:
        raise ValueError("expected finite statistics that round-trip through decimal text")
    return str(converted)


def _report(
    trial: Trial, arrivals: list[Arrival], queries: list[int], config: BlockedNull | None
) -> tuple[dict[str, object], bool]:
    declaration = trial.declaration
    model = trial.model
    hawkes_score = trial.hawkes_log_likelihood
    constant_score = trial.constant_log_likelihood
    delayed_features = (
        []
        if model is None
        else [
            {
                "as_of_ms": timestamp,
                "buy_intensity": _decimal_text(feature.buy),
                "sell_intensity": _decimal_text(feature.sell),
                "imbalance": _decimal_text(feature.imbalance),
            }
            for timestamp, feature in zip(
                queries, features(model, arrivals, queries, delay_ms=declaration.delay_ms), strict=True
            )
        ]
    )
    float_fields = [
        "beta",
        "baseline",
        "excitation",
        "hawkes_log_likelihood",
        "constant_log_likelihood",
        "buy_intensity",
        "sell_intensity",
        "imbalance",
    ]
    ledger: list[dict[str, object]] = [
        {
            "variant": "fixed_beta",
            "declaration": {
                "beta": _decimal_text(declaration.beta),
                "delay_ms": declaration.delay_ms,
                "start_ms": declaration.start_ms,
                "split_ms": declaration.split_ms,
                "end_ms": declaration.end_ms,
            },
            "baseline": None if model is None else [_decimal_text(rate) for rate in model.baseline],
            "excitation": None
            if model is None
            else [[_decimal_text(rate) for rate in row] for row in model.excitation],
            "hawkes_log_likelihood": None if hawkes_score is None else _decimal_text(hawkes_score),
            "constant_log_likelihood": None if constant_score is None else _decimal_text(constant_score),
            "failure": trial.failure,
        }
    ]
    report: dict[str, object] = {
        "classification": "exploratory",
        "delayed_features": delayed_features,
        "float_fields": float_fields,
        "trial_ledger": ledger,
    }
    failed = trial.failure is not None
    if config is not None:
        float_fields.append("upper_tail_fraction")
        observed = trial.hawkes_log_likelihood
        exceedances = 0
        for index, draw in enumerate(_blocked_draws(trial, arrivals, config), start=1):
            failed |= draw.failure is not None
            if draw.score is not None and observed is not None and draw.score >= observed:
                exceedances += 1
            constant = trial.constant_log_likelihood
            ledger.append(
                {
                    "variant": "blocked_permutation",
                    "draw": index,
                    "block_order": draw.block_order,
                    "hawkes_log_likelihood": None if draw.score is None else _decimal_text(draw.score),
                    "constant_log_likelihood": None if constant is None else _decimal_text(constant),
                    "failure": draw.failure,
                }
            )
        report["blocked_null"] = {
            "declaration": asdict(config),
            "upper_tail_fraction": None if failed else _decimal_text((1 + exceedances) / (1 + config.draws)),
        }
    return report, failed


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: python -m quant.hawkes INPUT.json", file=sys.stderr)
        return 2
    try:
        payload: object = json.loads(Path(sys.argv[1]).read_text(), object_pairs_hook=json_object)
        names = ("declaration", "arrivals", "as_of_ms")
        has_null = isinstance(payload, dict) and "blocked_null" in payload
        raw_declaration, raw_arrivals, raw_queries, *raw_null = fields(
            payload, *(names + ("blocked_null",) if has_null else names)
        )
        declaration = Declaration.from_json(raw_declaration)
        config = BlockedNull.from_json(raw_null[0], declaration) if raw_null else None
        if not isinstance(raw_arrivals, list):
            raise ValueError("expected an array of arrivals")
        arrivals = []
        for raw in raw_arrivals:
            timestamp, side = fields(raw, "received_ms", "side")
            arrivals.append(Arrival(milliseconds(timestamp), string(side)))
        if not isinstance(raw_queries, list):
            raise ValueError("expected an array of feature query timestamps")
        queries = [milliseconds(value) for value in raw_queries]
        if any(not declaration.split_ms <= query < declaration.end_ms for query in queries):
            raise ValueError("expected feature queries within the evaluation block")
        if queries != sorted(queries):
            raise ValueError("expected feature queries in timestamp order")
        trial = evaluate(declaration, arrivals)
        report, failed = _report(trial, arrivals, queries, config)
        print(json.dumps(report))
    except (OSError, ValueError, OverflowError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
