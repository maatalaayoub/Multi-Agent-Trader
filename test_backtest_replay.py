"""Offline tests for causal historical candle snapshots."""

import json
import math
import socket
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd

from unit_test_support import isolate_test_environment

isolate_test_environment()

from backtest.data import HistoricalOHLCV
from backtest.replay import (
    ReplayInputError,
    _snapshot,
    _validated_candles,
    replay_market_snapshots,
)


def _dataset(count: int, *, skip_index: int | None = None) -> HistoricalOHLCV:
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = []
    for index in range(count):
        if index == skip_index:
            continue
        close = 100.0 + index * 0.08 + math.sin(index / 3.0) * 0.4
        rows.append(
            {
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "timestamp": start + timedelta(hours=index),
                "open": close - 0.05,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 10.0 + index,
            }
        )
    candles = pd.DataFrame(rows)
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
    return HistoricalOHLCV(
        symbol="BTC/USDT",
        timeframe="1h",
        candles=candles,
        gaps=(),
    )


class CandleReplayTests(unittest.TestCase):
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

    def test_warmup_marks_snapshots_not_ready_until_indicators_are_available(self) -> None:
        short_run = list(replay_market_snapshots(_dataset(49)))
        self.assertFalse(short_run[-1]["ready"])
        self.assertEqual(short_run[-1]["readiness"], "warming_up")
        self.assertIsNone(short_run[-1]["indicators"]["EMA_50"])
        self.assertIsNotNone(short_run[-1]["support_resistance"]["support"])

        ready_run = list(replay_market_snapshots(_dataset(50)))
        self.assertTrue(ready_run[-1]["ready"])
        self.assertEqual(ready_run[-1]["readiness"], "ready")
        self.assertTrue(
            all(value is not None for value in ready_run[-1]["indicators"].values())
        )

    def test_single_pass_snapshots_match_prefix_reference_at_warmup_and_eval_boundaries(
        self,
    ) -> None:
        history = _dataset(96)
        actual = list(replay_market_snapshots(history))
        candles, interval = _validated_candles(history)
        reference = [
            _snapshot(
                history.symbol,
                history.timeframe,
                candles.iloc[:end],
                interval,
            )
            for end in range(1, len(candles) + 1)
        ]

        self.assertEqual(actual, reference)
        self.assertFalse(actual[48]["ready"])
        self.assertTrue(actual[49]["ready"])

        evaluation_start_index = 60
        evaluation_end_index = 80
        self.assertEqual(
            actual[evaluation_start_index - 1],
            reference[evaluation_start_index - 1],
        )
        self.assertEqual(
            actual[evaluation_start_index],
            reference[evaluation_start_index],
        )
        self.assertEqual(
            actual[evaluation_end_index],
            reference[evaluation_end_index],
        )

        flat_history = _dataset(55)
        flat_candles = flat_history.candles.copy()
        flat_candles.loc[:, ["open", "high", "low", "close"]] = [
            100.0,
            101.0,
            99.0,
            100.0,
        ]
        flat_history = HistoricalOHLCV(
            symbol=flat_history.symbol,
            timeframe=flat_history.timeframe,
            candles=flat_candles,
            gaps=(),
        )
        flat_actual = list(replay_market_snapshots(flat_history))
        flat_validated, flat_interval = _validated_candles(flat_history)
        flat_reference = [
            _snapshot(
                flat_history.symbol,
                flat_history.timeframe,
                flat_validated.iloc[:end],
                flat_interval,
            )
            for end in range(1, len(flat_validated) + 1)
        ]
        self.assertEqual(flat_actual, flat_reference)

        future_candles = history.candles.copy()
        future_candles.loc[
            evaluation_end_index + 1 :,
            ["open", "high", "low", "close"],
        ] = [180.0, 181.0, 179.0, 180.0]
        future_history = HistoricalOHLCV(
            symbol=history.symbol,
            timeframe=history.timeframe,
            candles=future_candles,
            gaps=(),
        )
        future_snapshots = list(replay_market_snapshots(future_history))
        self.assertEqual(
            future_snapshots[evaluation_end_index],
            actual[evaluation_end_index],
        )

    def test_snapshot_uses_explicit_close_time_and_preserves_open_timestamp(self) -> None:
        data = _dataset(3)

        snapshots = list(replay_market_snapshots(data))
        first = snapshots[0]

        self.assertEqual(len(snapshots), 3)
        self.assertEqual(first["timestamp_convention"], "candle_close_utc")
        self.assertEqual(first["candle_open_timestamp"], "2025-01-01T00:00:00Z")
        self.assertEqual(first["decision_timestamp"], "2025-01-01T01:00:00Z")
        self.assertEqual(first["last_closed_timestamp"], first["decision_timestamp"])
        self.assertEqual(
            first["recent_candles"][0]["open_timestamp"],
            first["candle_open_timestamp"],
        )
        self.assertEqual(
            first["recent_candles"][0]["close_timestamp"],
            first["decision_timestamp"],
        )

    def test_snapshot_is_identical_for_prefix_and_longer_future_series(self) -> None:
        full_data = _dataset(75)
        prefix_data = HistoricalOHLCV(
            symbol=full_data.symbol,
            timeframe=full_data.timeframe,
            candles=full_data.candles.iloc[:60].copy(),
            gaps=(),
        )

        full_snapshots = list(replay_market_snapshots(full_data))
        prefix_snapshots = list(replay_market_snapshots(prefix_data))

        self.assertEqual(prefix_snapshots[-1], full_snapshots[59])

    def test_replay_is_deterministic_and_json_serializable(self) -> None:
        data = _dataset(55)

        first_run = list(replay_market_snapshots(data))
        second_run = list(replay_market_snapshots(data))

        self.assertEqual(first_run, second_run)
        json.dumps(first_run, allow_nan=False)

    def test_invalid_or_gapped_input_is_rejected(self) -> None:
        invalid = _dataset(3)
        invalid.candles.loc[1, "high"] = 1.0
        with self.assertRaisesRegex(ReplayInputError, "high below"):
            list(replay_market_snapshots(invalid))

        gapped = _dataset(4, skip_index=2)
        with self.assertRaisesRegex(ReplayInputError, "interval gap"):
            list(replay_market_snapshots(gapped))


if __name__ == "__main__":
    unittest.main()
