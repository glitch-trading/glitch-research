from __future__ import annotations

import json
from argparse import ArgumentParser
from bisect import bisect_right
from dataclasses import asdict, dataclass, field
from decimal import Context, Decimal, DecimalException, Inexact, localcontext
from pathlib import Path
from statistics import mean, variance

FIVE_MINUTES = 300_000
FIFTEEN_MINUTES = 900_000
PLACEBO_OFFSET = 150_000
BASELINE_BINS = 3
BASELINE_END_OFFSET = 60_000


def _positive(value: object) -> Decimal:
    if isinstance(value, str):
        value = Decimal(value)
    if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
        raise ValueError("expected a positive, finite decimal string or Decimal")
    return value


def _milliseconds(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer milliseconds")
    return value


@dataclass(frozen=True)
class Config:
    window_ms: int
    max_gap_ms: int
    z_cutoff: Decimal
    near_fraction: Decimal

    def __post_init__(self) -> None:
        if not 0 < _milliseconds(self.window_ms) <= 30_000 or not _milliseconds(self.max_gap_ms):
            raise ValueError("expected window in (0, 30000] ms and positive gap tolerance")
        if _positive(self.near_fraction) > 1:
            raise ValueError("expected near fraction in (0, 1]")
        _positive(self.z_cutoff)
        if not isinstance(self.z_cutoff, Decimal) or not isinstance(self.near_fraction, Decimal):
            raise ValueError("expected Decimal config thresholds")


@dataclass(frozen=True)
class Declaration:
    asset: str
    regime: str
    provenance: str
    configs: tuple[Config, ...]

    def __post_init__(self) -> None:
        if self.asset != "BTC" or self.regime not in ("point", "average_60s"):
            raise ValueError("expected BTC and point or average_60s regime")
        if self.provenance not in ("synthetic", "exploratory"):
            raise ValueError("expected synthetic or exploratory provenance")
        if (
            not isinstance(self.configs, tuple)
            or not self.configs
            or any(not isinstance(config, Config) for config in self.configs)
            or len(set(self.configs)) != len(self.configs)
        ):
            raise ValueError("expected a nonempty tuple of unique declared configs")


@dataclass(frozen=True)
class Tick:
    time_ms: int
    price: Decimal
    size: Decimal
    side: str

    def __post_init__(self) -> None:
        _milliseconds(self.time_ms)
        if not isinstance(self.price, Decimal) or not isinstance(self.size, Decimal):
            raise ValueError("expected Decimal price and size")
        _positive(self.price)
        _positive(self.size)
        if self.side not in ("buy", "sell"):
            raise ValueError("expected aggressor side buy or sell")


@dataclass(frozen=True)
class Window:
    block_close_ms: int
    anchor_ms: int
    kind: str
    failure: str | None
    flow: Decimal | None = None
    baseline_flows: tuple[Decimal, ...] = ()
    pre_move: Decimal | None = None
    post_move: Decimal | None = None
    settlement_pressure: bool | None = None
    moneyness: str | None = None
    flow_z: Decimal | None = None


@dataclass(frozen=True)
class Trial:
    config: Config
    windows: tuple[Window, ...]
    failure: str | None
    complete_matched_blocks: int


@dataclass(frozen=True)
class Report:
    declaration: Declaration
    trials: tuple[Trial, ...]
    source: str = field(init=False, default="Hyperliquid trade ticks (proxy for settlement and underlying spot flow)")
    power: str = field(
        init=False,
        default="Descriptive and likely underpowered. One hour gives at most four matched blocks before gaps.",
    )
    method: str = field(
        init=False,
        default=(
            "Proxy adaptation of arXiv:2606.31675v2. Sum signed taker price times size in (T-s, T]. "
            "Standardize net flow against three equal-width baseline bins ending 60 seconds before T, using sample variance. "
            "Require a cutoff exceedance in either direction and a price move with the net flow followed by "
            "an opposite move over (T, T+s]. Near means pre-window price distance from the slot-open proxy "
            "price is at most the declared fraction of that opening price. Regime is supplied per recording."
        ),
    )
    float_values: tuple[str, ...] = field(init=False, default=())


def _flow(ticks: tuple[Tick, ...], start: int, stop: int) -> Decimal:
    with localcontext(Context(prec=50)) as context:
        context.traps[Inexact] = True
        return sum(
            (tick.price * tick.size * (1 if tick.side == "buy" else -1) for tick in ticks[start:stop]),
            Decimal(0),
        )


def _window(
    ticks: tuple[Tick, ...],
    times: tuple[int, ...],
    config: Config,
    block: int,
    anchor: int,
    opening: int,
    kind: str,
) -> Window:
    width = config.window_ms
    body_start = anchor - BASELINE_END_OFFSET - BASELINE_BINS * width
    end = anchor + width
    opening_idx = bisect_right(times, opening) - 1
    body_idx = bisect_right(times, body_start) - 1
    if opening_idx < 0 or body_idx < 0 or end > times[-1]:
        return Window(block, anchor, kind, "outside_recording")

    pre_idx = bisect_right(times, anchor - width)
    close_idx = bisect_right(times, anchor)
    post_idx = bisect_right(times, end)
    covered = times[body_idx:post_idx]
    if (
        opening - times[opening_idx] > config.max_gap_ms
        or end - covered[-1] > config.max_gap_ms
        or any(right - left > config.max_gap_ms for left, right in zip(covered, covered[1:]))
        or (post_idx < len(times) and times[post_idx] - covered[-1] > config.max_gap_ms and end > covered[-1])
    ):
        return Window(block, anchor, kind, "gap")

    edges = [bisect_right(times, body_start + step * width) for step in range(BASELINE_BINS + 1)]
    try:
        baseline = tuple(_flow(ticks, left, right) for left, right in zip(edges, edges[1:]))
        flow = _flow(ticks, pre_idx, close_idx)
        with localcontext(Context(prec=50)):
            center = mean(baseline)
            spread = variance(baseline)
            pre = ticks[pre_idx - 1].price
            close = ticks[close_idx - 1].price
            post = ticks[post_idx - 1].price
            reference = ticks[opening_idx].price
            moneyness = "near" if abs(pre - reference) <= reference * config.near_fraction else "far"
            pre_move = close - pre
            post_move = post - close
            if not spread:
                return Window(
                    block,
                    anchor,
                    kind,
                    "zero_baseline_variance",
                    flow,
                    baseline,
                    pre_move,
                    post_move,
                    moneyness=moneyness,
                )
            z = (flow - center) / spread.sqrt()
            pressure = abs(z) > config.z_cutoff and flow * z > 0 and flow * pre_move > 0 and flow * post_move < 0
            return Window(block, anchor, kind, None, flow, baseline, pre_move, post_move, pressure, moneyness, z)
    except DecimalException:
        return Window(block, anchor, kind, "decimal_range")


def _trial(ticks: tuple[Tick, ...], times: tuple[int, ...], config: Config) -> Trial:
    windows: list[Window] = []
    complete = 0
    if times:
        first_block = (times[0] // FIFTEEN_MINUTES + 1) * FIFTEEN_MINUTES
        for block in range(first_block, times[-1] + 1, FIFTEEN_MINUTES):
            five = block - FIVE_MINUTES
            pair = (
                _window(ticks, times, config, block, five, five - FIVE_MINUTES, "5m_only"),
                _window(ticks, times, config, block, five - PLACEBO_OFFSET, five - FIVE_MINUTES, "5m_placebo"),
                _window(ticks, times, config, block, block, block - FIFTEEN_MINUTES, "15m_shared"),
                _window(ticks, times, config, block, block - PLACEBO_OFFSET, block - FIFTEEN_MINUTES, "15m_placebo"),
            )
            windows.extend(pair)
            complete += all(row.failure is None for row in pair)
    failure = None if complete else ("no_complete_matched_blocks" if windows else "no_candidate_blocks")
    return Trial(config, tuple(windows), failure, complete)


def evaluate(ticks: tuple[Tick, ...], declaration: Declaration) -> Report:
    times = tuple(tick.time_ms for tick in ticks)
    if any(left > right for left, right in zip(times, times[1:])):
        raise ValueError("expected chronological ticks from one recording, with ties in feed order")
    return Report(declaration, tuple(_trial(ticks, times, config) for config in declaration.configs))


def _fields(value: object, *names: str) -> tuple[object, ...]:
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"expected exactly these JSON fields: {', '.join(names)}")
    fields: tuple[object, ...] = tuple(value[name] for name in names)
    return fields


def _string(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("expected a JSON string")
    return value


def _config(value: object) -> Config:
    width, gap, cutoff, near = _fields(value, "window_ms", "max_gap_ms", "z_cutoff", "near_fraction")
    return Config(_milliseconds(width), _milliseconds(gap), _positive(_string(cutoff)), _positive(_string(near)))


def _tick(value: object) -> Tick:
    time, price, size, side = _fields(value, "time_ms", "price", "size", "side")
    return Tick(_milliseconds(time), _positive(_string(price)), _positive(_string(size)), _string(side))


def _json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("expected unique JSON object fields")
    return result


def main() -> None:
    parser = ArgumentParser(description="Run the offline BTC settlement-window proxy diagnostic")
    parser.add_argument("input", type=Path, help="JSON file containing declaration and trade ticks")
    args = parser.parse_args()
    try:
        declaration, ticks = _fields(
            json.loads(args.input.read_text(), object_pairs_hook=_json_object), "declaration", "ticks"
        )
        asset, regime, provenance, configs = _fields(declaration, "asset", "regime", "provenance", "configs")
        if not isinstance(configs, list) or not isinstance(ticks, list):
            raise ValueError("expected arrays for configs and ticks")
        declared = Declaration(_string(asset), _string(regime), _string(provenance), tuple(map(_config, configs)))
        report = evaluate(tuple(map(_tick, ticks)), declared)
    except (OSError, ValueError, DecimalException) as error:
        parser.error(str(error))
    print(json.dumps(asdict(report), default=str, allow_nan=False))


if __name__ == "__main__":
    main()
