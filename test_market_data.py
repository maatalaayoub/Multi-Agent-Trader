"""Offline tests for closed-candle market data and local indicators."""

import json
import unittest
from unittest.mock import patch

import ccxt
import pandas as pd

from unit_test_support import isolate_test_environment

isolate_test_environment()

import data.market_data as market_data


def _candles(limit: int) -> list[list[float]]:
    start = 1_700_000_000_000
    result = []
    for index in range(limit):
        close = 100.0 + index * 0.25
        result.append(
            [
                start + index * 60 * 60 * 1000,
                close - 0.1,
                close + 1.0,
                close - 1.0,
                close,
                10.0 + index,
            ]
        )
    return result


class FakeExchange:
    def __init__(self, candles: list[list[float]]) -> None:
        self.candles = candles
        self.sandbox = False
        self.fetch_arguments = None

    def set_sandbox_mode(self, enabled: bool) -> None:
        self.sandbox = enabled

    def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int) -> list[list[float]]:
        self.fetch_arguments = (symbol, timeframe, limit)
        return self.candles[:limit]


class MarketDataTests(unittest.TestCase):
    def test_fetch_uses_sandbox_and_excludes_forming_candle(self) -> None:
        rows = _candles(60)
        exchange = FakeExchange(rows)
        with (
            patch.object(market_data, "USE_TESTNET", True),
            patch.object(market_data.ccxt, "binance", return_value=exchange),
        ):
            frame = market_data.fetch_market_data("ETH/USDT", "1h", limit=60)

        self.assertTrue(exchange.sandbox)
        self.assertEqual(exchange.fetch_arguments, ("ETH/USDT", "1h", 60))
        self.assertEqual(len(frame), 59)
        self.assertEqual(frame.iloc[-1]["close"], rows[-2][4])
        self.assertEqual(str(frame.index.tz), "UTC")
        for column in ("open", "high", "low", "close", "volume"):
            self.assertTrue(pd.api.types.is_numeric_dtype(frame[column]))

    def test_snapshot_is_json_serializable_and_contains_indicators(self) -> None:
        rows = _candles(60)
        exchange = FakeExchange(rows)
        with (
            patch.object(market_data, "USE_TESTNET", True),
            patch.object(market_data.ccxt, "binance", return_value=exchange),
        ):
            snapshot = market_data.get_market_snapshot(limit=60)

        json.dumps(snapshot, allow_nan=False)
        self.assertEqual(snapshot["last_close_price"], rows[-2][4])
        self.assertEqual(len(snapshot["recent_candles"]), 5)
        self.assertTrue(
            {"EMA_20", "EMA_50", "RSI_14", "MACD", "ATR_14"}.issubset(
                snapshot["indicators"]
            )
        )
        self.assertLessEqual(
            snapshot["support_resistance"]["support"],
            snapshot["last_close_price"],
        )
        self.assertGreaterEqual(
            snapshot["support_resistance"]["resistance"],
            snapshot["last_close_price"],
        )

    def test_invalid_limit_fails_before_exchange_initialization(self) -> None:
        with patch.object(market_data.ccxt, "binance") as binance:
            with self.assertRaises(ValueError):
                market_data.fetch_market_data(limit=1)
        binance.assert_not_called()

    def test_exchange_errors_are_reported_as_market_data_errors(self) -> None:
        with patch.object(
            market_data.ccxt,
            "binance",
            side_effect=ccxt.NetworkError("mock offline"),
        ):
            with self.assertRaises(market_data.MarketDataError):
                market_data.fetch_market_data(limit=60)


if __name__ == "__main__":
    unittest.main()
