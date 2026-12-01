"""Offline tests for timestamp-exact historical decision matching."""

import socket
import unittest
from unittest.mock import patch

from unit_test_support import isolate_test_environment

isolate_test_environment()

from backtest.decisions import (
    DecisionValidationError,
    TimestampedDecisionProvider,
)


SYMBOL = "BTC/USDT"
TIMEFRAME = "1h"


def _record(timestamp: str, **updates: object) -> dict[str, object]:
    decision: dict[str, object] = {
        "symbol": SYMBOL,
        "timeframe": TIMEFRAME,
        "decision_timestamp": timestamp,
        "signal": "BUY",
        "confidence": 80,
        "risk_levels": {
            "suggested_entry": 100.0,
            "stop_loss": 95.0,
            "take_profit": 110.0,
        },
    }
    decision.update(updates)
    return decision


def _snapshot(timestamp: str, **updates: str) -> dict[str, str]:
    snapshot = {
        "symbol": SYMBOL,
        "timeframe": TIMEFRAME,
        "decision_timestamp": timestamp,
    }
    snapshot.update(updates)
    return snapshot


class TimestampedDecisionProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.socket_patch = patch(
            "socket.socket",
            side_effect=AssertionError("Network access is forbidden in these tests."),
        )
        self.connection_patch = patch(
            "socket.create_connection",
            side_effect=AssertionError("Network access is forbidden in these tests."),
        )
        self.socket_patch.start()
        self.connection_patch.start()
        self.addCleanup(self.socket_patch.stop)
        self.addCleanup(self.connection_patch.stop)

    def test_valid_decision_matches_and_normalizes_timestamp_to_utc(self) -> None:
        provider = TimestampedDecisionProvider(
            [_record("2025-01-01T02:00:00+02:00")],
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
        )

        result = provider.decision_for(_snapshot("2025-01-01T00:00:00Z"))

        self.assertEqual(result["signal"], "BUY")
        self.assertEqual(result["confidence"], 80)
        self.assertEqual(result["decision_timestamp"], "2025-01-01T00:00:00Z")
        self.assertEqual(result["decision_status"], "matched")
        self.assertEqual(
            result["risk_levels"],
            {"suggested_entry": 100.0, "stop_loss": 95.0, "take_profit": 110.0},
        )

    def test_invalid_schema_signal_confidence_and_risk_levels_are_rejected(self) -> None:
        missing_field = _record("2025-01-01T00:00:00Z")
        del missing_field["decision_timestamp"]
        invalid_records = (
            (missing_field, "missing required fields"),
            (_record("2025-01-01T00:00:00Z", confidence=101), "confidence"),
            (_record("2025-01-01T00:00:00Z", confidence=True), "confidence"),
            (_record("2025-01-01T00:00:00Z", signal="buy"), "signal"),
            (_record("2025-01-01T00:00:00Z", signal=[]), "signal"),
            (
                _record(
                    "2025-01-01T00:00:00Z",
                    risk_levels={"suggested_entry": 100, "stop_loss": 95},
                ),
                "risk_levels must contain",
            ),
            (
                _record(
                    "2025-01-01T00:00:00Z",
                    risk_levels={
                        "suggested_entry": 100,
                        "stop_loss": 105,
                        "take_profit": 110,
                    },
                ),
                "BUY risk_levels",
            ),
            (
                _record(
                    "2025-01-01T00:00:00Z",
                    risk_levels={
                        "suggested_entry": float("inf"),
                        "stop_loss": 95.0,
                        "take_profit": 110.0,
                    },
                ),
                "positive finite number",
            ),
            (
                _record("2025-01-01T00:00:00Z", unexpected="value"),
                "unsupported fields",
            ),
        )
        for record, message in invalid_records:
            with self.subTest(message=message):
                with self.assertRaisesRegex(DecisionValidationError, message):
                    TimestampedDecisionProvider(
                        [record], symbol=SYMBOL, timeframe=TIMEFRAME
                    )

    def test_naive_malformed_and_duplicate_timestamps_are_rejected(self) -> None:
        for timestamp in ("2025-01-01T00:00:00", "not-a-timestamp"):
            with self.subTest(timestamp=timestamp):
                with self.assertRaisesRegex(DecisionValidationError, "ISO-8601"):
                    TimestampedDecisionProvider(
                        [_record(timestamp)], symbol=SYMBOL, timeframe=TIMEFRAME
                    )

        duplicate = _record("2025-01-01T00:00:00Z")
        with self.assertRaisesRegex(DecisionValidationError, "Duplicate decision"):
            TimestampedDecisionProvider(
                [duplicate, duplicate], symbol=SYMBOL, timeframe=TIMEFRAME
            )

    def test_missing_or_non_matching_timestamp_fails_closed_as_hold(self) -> None:
        provider = TimestampedDecisionProvider(
            [_record("2025-01-01T01:00:00Z")],
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
        )

        result = provider.decision_for(_snapshot("2025-01-01T00:00:00Z"))

        self.assertEqual(result["signal"], "HOLD")
        self.assertEqual(result["decision_status"], "missing")
        self.assertIn("No local decision matches", result["reason"])

    def test_decision_and_snapshot_symbol_timeframe_must_match_provider(self) -> None:
        with self.assertRaisesRegex(DecisionValidationError, "symbol does not match"):
            TimestampedDecisionProvider(
                [_record("2025-01-01T00:00:00Z", symbol="ETH/USDT")],
                symbol=SYMBOL,
                timeframe=TIMEFRAME,
            )
        with self.assertRaisesRegex(DecisionValidationError, "timeframe does not match"):
            TimestampedDecisionProvider(
                [_record("2025-01-01T00:00:00Z", timeframe="15m")],
                symbol=SYMBOL,
                timeframe=TIMEFRAME,
            )

        provider = TimestampedDecisionProvider(
            [], symbol=SYMBOL, timeframe=TIMEFRAME
        )
        with self.assertRaisesRegex(DecisionValidationError, "snapshot symbol"):
            provider.decision_for(
                _snapshot("2025-01-01T00:00:00Z", symbol="ETH/USDT")
            )
        with self.assertRaisesRegex(DecisionValidationError, "snapshot timeframe"):
            provider.decision_for(
                _snapshot("2025-01-01T00:00:00Z", timeframe="15m")
            )

    def test_future_decision_is_never_used_for_an_earlier_snapshot(self) -> None:
        provider = TimestampedDecisionProvider(
            [_record("2025-01-01T01:00:00Z")],
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
        )

        earlier = provider.decision_for(_snapshot("2025-01-01T00:00:00Z"))
        exact_time = provider.decision_for(_snapshot("2025-01-01T01:00:00Z"))
        later = provider.decision_for(_snapshot("2025-01-01T02:00:00Z"))

        self.assertEqual(earlier["signal"], "HOLD")
        self.assertEqual(exact_time["signal"], "BUY")
        self.assertEqual(later["signal"], "HOLD")


if __name__ == "__main__":
    unittest.main()
