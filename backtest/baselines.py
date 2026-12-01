"""Deterministic technical benchmark decision provider for offline replay."""

import math
from collections.abc import Iterable, Mapping
from typing import Any


BASELINE_ID = "deterministic-technical"
BASELINE_METADATA = {
    "id": BASELINE_ID,
    "label": "Deterministic EMA crossover technical benchmark",
    "classification": "offline benchmark; not the current LLM analyst",
    "parameters": {
        "fast_ema": "EMA_20",
        "slow_ema": "EMA_50",
        "atr": "ATR_14",
        "stop_loss_atr_multiple": 2.0,
        "take_profit_atr_multiple": 4.0,
    },
    "entry_rule": (
        "When flat, BUY only when EMA_20 crosses from less-than-or-equal to "
        "EMA_50 on the previous ready snapshot to greater than EMA_50 on the "
        "current ready snapshot."
    ),
    "exit_rule": (
        "When logically long after a prior BUY signal, SELL only when EMA_20 "
        "crosses from greater-than-or-equal to EMA_50 to less than EMA_50."
    ),
    "risk_rule": (
        "BUY risk levels use the decision-close price as suggested_entry, "
        "stop_loss = entry - 2 * ATR_14, and take_profit = entry + 4 * ATR_14. "
        "A BUY is HOLD if these levels are not positive and ordered."
    ),
    "warmup_rule": (
        "Emit HOLD until the snapshot and preceding snapshot are ready and "
        "EMA_20, EMA_50, ATR_14, and close are finite and positive."
    ),
    "lookahead_policy": (
        "Each decision uses only the current completed replay snapshot and its "
        "immediately preceding completed snapshot; later candles are never read."
    ),
    "sell_policy": (
        "A SELL decision is emitted only after this provider has emitted BUY. "
        "The simulated Spot broker remains authoritative and rejects sells "
        "without inventory; it cannot create a short."
    ),
}


class BaselineInputError(ValueError):
    """Raised when a replay snapshot cannot be used by the baseline."""


def generate_baseline_decisions(
    snapshots: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Generate exact-close timestamped decisions for the fixed EMA benchmark."""
    if isinstance(snapshots, (str, bytes, Mapping)):
        raise BaselineInputError("snapshots must be an iterable of snapshot objects.")
    try:
        iterator = iter(snapshots)
    except TypeError as error:
        raise BaselineInputError(
            "snapshots must be an iterable of snapshot objects."
        ) from error

    decisions: list[dict[str, Any]] = []
    previous_values: tuple[float, float] | None = None
    symbol: str | None = None
    timeframe: str | None = None
    logically_long = False

    for index, snapshot in enumerate(iterator):
        if not isinstance(snapshot, Mapping):
            raise BaselineInputError(f"snapshot {index} must be an object.")
        current_symbol = snapshot.get("symbol")
        current_timeframe = snapshot.get("timeframe")
        timestamp = snapshot.get("decision_timestamp")
        if not isinstance(current_symbol, str) or not current_symbol.strip():
            raise BaselineInputError(f"snapshot {index} has an invalid symbol.")
        if not isinstance(current_timeframe, str) or not current_timeframe.strip():
            raise BaselineInputError(f"snapshot {index} has an invalid timeframe.")
        if not isinstance(timestamp, str) or not timestamp:
            raise BaselineInputError(
                f"snapshot {index} has an invalid decision_timestamp."
            )
        if symbol is None:
            symbol = current_symbol
            timeframe = current_timeframe
        elif current_symbol != symbol or current_timeframe != timeframe:
            raise BaselineInputError(
                "All baseline snapshots must use the same symbol and timeframe."
            )

        current_values = _ready_values(snapshot)
        signal = "HOLD"
        risk_levels = None
        if current_values is not None and previous_values is not None:
            previous_fast, previous_slow = previous_values
            fast, slow, atr, close = current_values
            if (
                logically_long
                and previous_fast >= previous_slow
                and fast < slow
            ):
                signal = "SELL"
                logically_long = False
            elif (
                not logically_long
                and previous_fast <= previous_slow
                and fast > slow
            ):
                levels = _buy_risk_levels(close, atr)
                if levels is not None:
                    signal = "BUY"
                    risk_levels = levels
                    logically_long = True

        decision: dict[str, Any] = {
            "symbol": current_symbol,
            "timeframe": current_timeframe,
            "decision_timestamp": timestamp,
            "signal": signal,
        }
        if risk_levels is not None:
            decision["risk_levels"] = risk_levels
        decisions.append(decision)
        previous_values = (
            (current_values[0], current_values[1])
            if current_values is not None
            else None
        )

    return decisions


def _ready_values(
    snapshot: Mapping[str, Any],
) -> tuple[float, float, float, float] | None:
    if snapshot.get("ready") is not True:
        return None
    indicators = snapshot.get("indicators")
    if not isinstance(indicators, Mapping):
        return None
    fast = _positive_finite(indicators.get("EMA_20"))
    slow = _positive_finite(indicators.get("EMA_50"))
    atr = _positive_finite(indicators.get("ATR_14"))
    close = _positive_finite(snapshot.get("last_close_price"))
    if fast is None or slow is None or atr is None or close is None:
        return None
    return fast, slow, atr, close


def _positive_finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return number


def _buy_risk_levels(
    entry: float, atr: float
) -> dict[str, float] | None:
    stop_loss = entry - 2.0 * atr
    take_profit = entry + 4.0 * atr
    if (
        not math.isfinite(stop_loss)
        or not math.isfinite(take_profit)
        or stop_loss <= 0
        or not stop_loss < entry < take_profit
    ):
        return None
    return {
        "suggested_entry": entry,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
    }
