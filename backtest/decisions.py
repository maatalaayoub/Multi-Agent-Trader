"""Offline provider for locally supplied, timestamped replay decisions."""

import math
import re
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any, Protocol


_REQUIRED_FIELDS = frozenset(
    {"symbol", "timeframe", "decision_timestamp", "signal"}
)
_OPTIONAL_FIELDS = frozenset({"confidence", "risk_levels"})
_RISK_LEVEL_FIELDS = frozenset(
    {"suggested_entry", "stop_loss", "take_profit"}
)
_TIMESTAMP_PATTERN = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?"
    r"(?:Z|[+-]\d{2}:\d{2})$"
)


class DecisionValidationError(ValueError):
    """Raised when a local historical decision or replay snapshot is invalid."""


class DecisionProvider(Protocol):
    """Interface for obtaining a decision for one replay snapshot."""

    def decision_for(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        """Return the decision matching this snapshot's decision timestamp."""


class TimestampedDecisionProvider:
    """Match validated local decisions to snapshots by exact close timestamp.

    Missing timestamps return a HOLD. Decisions are never carried between
    timestamps, and this provider has no LLM, network, or live-module access.
    """

    def __init__(
        self,
        decisions: Iterable[Mapping[str, Any]],
        *,
        symbol: str,
        timeframe: str,
    ) -> None:
        self.symbol = _required_text(symbol, "provider symbol")
        self.timeframe = _required_text(timeframe, "provider timeframe")
        self._decisions: dict[str, dict[str, Any]] = {}

        if isinstance(decisions, (str, bytes, Mapping)):
            raise DecisionValidationError(
                "decisions must be an iterable of decision objects."
            )
        try:
            iterator = iter(decisions)
        except TypeError as error:
            raise DecisionValidationError(
                "decisions must be an iterable of decision objects."
            ) from error

        for index, raw_decision in enumerate(iterator):
            decision = self._validate_decision(raw_decision, index)
            timestamp = decision["decision_timestamp"]
            if timestamp in self._decisions:
                raise DecisionValidationError(
                    f"Duplicate decision timestamp: {timestamp}."
                )
            self._decisions[timestamp] = decision

    def decision_for(self, snapshot: Mapping[str, Any]) -> dict[str, Any]:
        """Return an exact-time decision, or a deterministic HOLD if missing."""
        if not isinstance(snapshot, Mapping):
            raise DecisionValidationError("Replay snapshot must be an object.")

        symbol = _required_text(snapshot.get("symbol"), "snapshot symbol")
        timeframe = _required_text(snapshot.get("timeframe"), "snapshot timeframe")
        if symbol != self.symbol:
            raise DecisionValidationError(
                "Replay snapshot symbol does not match the decision provider."
            )
        if timeframe != self.timeframe:
            raise DecisionValidationError(
                "Replay snapshot timeframe does not match the decision provider."
            )
        timestamp = _parse_timestamp(
            snapshot.get("decision_timestamp"), "snapshot decision_timestamp"
        )

        matched = self._decisions.get(timestamp)
        if matched is None:
            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "decision_timestamp": timestamp,
                "signal": "HOLD",
                "decision_status": "missing",
                "reason": "No local decision matches this replay timestamp.",
            }

        result = dict(matched)
        if "risk_levels" in result:
            result["risk_levels"] = dict(result["risk_levels"])
        result["decision_status"] = "matched"
        return result

    def _validate_decision(
        self, raw_decision: Mapping[str, Any], index: int
    ) -> dict[str, Any]:
        label = f"decision {index}"
        if not isinstance(raw_decision, Mapping):
            raise DecisionValidationError(f"{label} must be an object.")

        keys = set(raw_decision)
        if any(not isinstance(key, str) for key in keys):
            raise DecisionValidationError(f"{label} field names must be strings.")
        missing = _REQUIRED_FIELDS - keys
        extra = keys - _REQUIRED_FIELDS - _OPTIONAL_FIELDS
        if missing:
            raise DecisionValidationError(
                f"{label} is missing required fields: {', '.join(sorted(missing))}."
            )
        if extra:
            raise DecisionValidationError(
                f"{label} has unsupported fields: {', '.join(sorted(extra))}."
            )

        symbol = _required_text(raw_decision["symbol"], f"{label} symbol")
        timeframe = _required_text(raw_decision["timeframe"], f"{label} timeframe")
        if symbol != self.symbol:
            raise DecisionValidationError(
                f"{label} symbol does not match the provider symbol."
            )
        if timeframe != self.timeframe:
            raise DecisionValidationError(
                f"{label} timeframe does not match the provider timeframe."
            )

        timestamp = _parse_timestamp(
            raw_decision["decision_timestamp"],
            f"{label} decision_timestamp",
        )
        signal = raw_decision["signal"]
        if not isinstance(signal, str) or signal not in {"BUY", "SELL", "HOLD"}:
            raise DecisionValidationError(
                f"{label} signal must be BUY, SELL, or HOLD."
            )

        decision: dict[str, Any] = {
            "symbol": symbol,
            "timeframe": timeframe,
            "decision_timestamp": timestamp,
            "signal": signal,
        }
        if "confidence" in raw_decision:
            confidence = raw_decision["confidence"]
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, int)
                or not 0 <= confidence <= 100
            ):
                raise DecisionValidationError(
                    f"{label} confidence must be an integer from 0 to 100."
                )
            decision["confidence"] = confidence
        if "risk_levels" in raw_decision:
            decision["risk_levels"] = _validate_risk_levels(
                raw_decision["risk_levels"], signal, label
            )
        return decision


def _validate_risk_levels(
    raw_levels: Any, signal: str, label: str
) -> dict[str, float | None]:
    if not isinstance(raw_levels, Mapping):
        raise DecisionValidationError(f"{label} risk_levels must be an object.")
    keys = set(raw_levels)
    if any(not isinstance(key, str) for key in keys):
        raise DecisionValidationError(
            f"{label} risk_levels field names must be strings."
        )
    if keys != _RISK_LEVEL_FIELDS:
        missing = _RISK_LEVEL_FIELDS - keys
        extra = keys - _RISK_LEVEL_FIELDS
        details = []
        if missing:
            details.append("missing " + ", ".join(sorted(missing)))
        if extra:
            details.append("unsupported " + ", ".join(sorted(extra)))
        raise DecisionValidationError(
            f"{label} risk_levels must contain suggested_entry, stop_loss, "
            f"and take_profit ({'; '.join(details)})."
        )

    levels: dict[str, float | None] = {}
    for name in ("suggested_entry", "stop_loss", "take_profit"):
        value = raw_levels[name]
        if value is None:
            levels[name] = None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DecisionValidationError(
                f"{label} risk_levels.{name} must be a positive finite number or null."
            )
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            raise DecisionValidationError(
                f"{label} risk_levels.{name} must be a positive finite number or null."
            )
        levels[name] = number

    values = (levels["suggested_entry"], levels["stop_loss"], levels["take_profit"])
    if signal == "HOLD":
        if any(value is not None for value in values):
            raise DecisionValidationError(
                f"{label} HOLD risk_levels must all be null."
            )
    elif any(value is None for value in values):
        raise DecisionValidationError(
            f"{label} {signal} risk_levels must all be positive numbers."
        )
    elif signal == "BUY" and not values[1] < values[0] < values[2]:
        raise DecisionValidationError(
            f"{label} BUY risk_levels must satisfy stop_loss < "
            "suggested_entry < take_profit."
        )
    elif signal == "SELL" and not values[2] < values[0] < values[1]:
        raise DecisionValidationError(
            f"{label} SELL risk_levels must satisfy take_profit < "
            "suggested_entry < stop_loss."
        )
    return levels


def _required_text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise DecisionValidationError(f"{label} must be a non-empty trimmed string.")
    return value


def _parse_timestamp(value: Any, label: str) -> str:
    if not isinstance(value, str) or _TIMESTAMP_PATTERN.fullmatch(value) is None:
        raise DecisionValidationError(
            f"{label} must be an ISO-8601 timestamp with an explicit timezone."
        )
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise DecisionValidationError(f"{label} is not a valid timestamp.") from error
    if parsed.tzinfo is None:
        raise DecisionValidationError(
            f"{label} must include an explicit timezone."
        )
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
