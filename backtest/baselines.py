"""Online deterministic technical benchmark provider for offline simulation."""

import math
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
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
        "When broker inventory is zero, BUY only when EMA_20 crosses from "
        "less-than-or-equal to EMA_50 on the previous ready snapshot to "
        "greater than EMA_50 on the current ready snapshot. A protective exit "
        "that closed during the current bar defers entry evaluation until the "
        "next decision timestamp."
    ),
    "exit_rule": (
        "When broker inventory is positive, SELL when EMA_20 crosses from "
        "greater-than-or-equal to EMA_50 to less than EMA_50. If that SELL is "
        "partial, repeat SELL at subsequent closes until inventory is zero."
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
        "Position state is read from the broker's current base inventory, not "
        "from prior signals. A pending protective exit takes precedence and "
        "causes HOLD until the simulator clears that state; this provider "
        "never creates short inventory."
    ),
    "protective_exit_policy": (
        "If a stop-loss or take-profit is pending, return HOLD and do not queue "
        "a competing signal order. If a protective exit closes the position "
        "during the current bar, defer any new BUY evaluation until the next "
        "close decision."
    ),
}


class BaselineInputError(ValueError):
    """Raised when a replay snapshot cannot be used by the baseline."""


class DeterministicTechnicalBaselineProvider:
    """Make one baseline decision using the current snapshot and broker state."""

    def __init__(
        self,
        *,
        symbol: str,
        timeframe: str,
        evaluation_start: str | None = None,
    ) -> None:
        if not isinstance(symbol, str) or not symbol.strip():
            raise BaselineInputError("baseline symbol must be non-empty text.")
        if not isinstance(timeframe, str) or not timeframe.strip():
            raise BaselineInputError("baseline timeframe must be non-empty text.")
        self.symbol = symbol
        self.timeframe = timeframe
        self.evaluation_start = (
            _utc_close_timestamp(evaluation_start)
            if evaluation_start is not None
            else None
        )
        self._previous_values: tuple[float, float] | None = None
        self._exit_requested = False

    def seed_previous_snapshot(self, snapshot: Mapping[str, Any]) -> None:
        """Seed the indicator state from the final ready warm-up close."""
        if self.evaluation_start is None:
            raise BaselineInputError(
                "A warm-up snapshot can only seed an evaluation-mode provider."
            )
        if not isinstance(snapshot, Mapping):
            raise BaselineInputError("Warm-up snapshot must be an object.")
        if snapshot.get("symbol") != self.symbol or snapshot.get(
            "timeframe"
        ) != self.timeframe:
            raise BaselineInputError(
                "Warm-up snapshot identity does not match the baseline provider."
            )
        timestamp = snapshot.get("decision_timestamp")
        if not isinstance(timestamp, str) or _utc_close_timestamp(timestamp) >= self.evaluation_start:
            raise BaselineInputError(
                "Warm-up snapshot must precede the evaluation start."
            )
        values = _ready_values(snapshot)
        if values is None:
            raise BaselineInputError(
                "The preceding warm-up snapshot is not ready for baseline evaluation."
            )
        if self._previous_values is not None:
            raise BaselineInputError("Warm-up snapshot has already been seeded.")
        self._previous_values = (values[0], values[1])

    def decision_for(
        self,
        snapshot: Mapping[str, Any],
        broker_state: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return one decision; no future snapshots or emitted-position state."""
        if not isinstance(snapshot, Mapping):
            raise BaselineInputError("Replay snapshot must be an object.")
        if not isinstance(broker_state, Mapping):
            raise BaselineInputError("Broker state must be a read-only mapping.")

        symbol = snapshot.get("symbol")
        timeframe = snapshot.get("timeframe")
        timestamp = snapshot.get("decision_timestamp")
        if symbol != self.symbol or timeframe != self.timeframe:
            raise BaselineInputError(
                "Replay snapshot identity does not match the baseline provider."
            )
        if not isinstance(timestamp, str) or not timestamp:
            raise BaselineInputError("Snapshot decision_timestamp is invalid.")

        inventory = _nonnegative_finite(broker_state.get("base_inventory"))
        pending_exit = broker_state.get("protective_exit_pending")
        protective_exit_closed = broker_state.get(
            "protective_exit_closed_this_bar"
        )
        if inventory is None:
            raise BaselineInputError("Broker base_inventory must be finite and non-negative.")
        if not isinstance(pending_exit, bool) or not isinstance(
            protective_exit_closed, bool
        ):
            raise BaselineInputError("Broker protective-exit state must be boolean.")

        current_values = _ready_values(snapshot)
        cross_up = False
        cross_down = False
        if current_values is not None and self._previous_values is not None:
            previous_fast, previous_slow = self._previous_values
            fast, slow, _, _ = current_values
            cross_up = previous_fast <= previous_slow and fast > slow
            cross_down = previous_fast >= previous_slow and fast < slow

        signal = "HOLD"
        risk_levels = None
        if self.evaluation_start is not None and _utc_close_timestamp(
            timestamp
        ) < self.evaluation_start:
            self._exit_requested = False
        elif pending_exit:
            signal = "HOLD"
        elif inventory > 0.0:
            if cross_down:
                self._exit_requested = True
            if self._exit_requested:
                signal = "SELL"
        else:
            self._exit_requested = False
            if not protective_exit_closed and cross_up and current_values is not None:
                _, _, atr, close = current_values
                risk_levels = _buy_risk_levels(close, atr)
                if risk_levels is not None:
                    signal = "BUY"

        decision: dict[str, Any] = {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "decision_timestamp": timestamp,
            "signal": signal,
        }
        if risk_levels is not None:
            decision["risk_levels"] = risk_levels

        self._previous_values = (
            (current_values[0], current_values[1])
            if current_values is not None
            else None
        )
        return decision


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


def _nonnegative_finite(value: Any) -> float | None:
    number = _positive_finite(value)
    if number is not None:
        return number
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) and number == 0 else None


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


def _utc_close_timestamp(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise BaselineInputError(
            "Evaluation timestamps must be ISO-8601 UTC close timestamps."
        )
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise BaselineInputError(
            "Evaluation timestamps must be ISO-8601 UTC close timestamps."
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise BaselineInputError(
            "Evaluation timestamps must use an explicit UTC timezone."
        )
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
