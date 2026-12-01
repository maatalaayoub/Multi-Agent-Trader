"""Deterministic tests for the local-only historical OHLCV CSV loader."""

import csv
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from unit_test_support import isolate_test_environment

isolate_test_environment()

from backtest.data import HistoricalDataError, REQUIRED_COLUMNS, load_ohlcv_csv


def _row(timestamp: str, **updates: str) -> dict[str, str]:
    row = {
        "symbol": "BTC/USDT",
        "timeframe": "1h",
        "timestamp": timestamp,
        "open": "100",
        "high": "105",
        "low": "98",
        "close": "102",
        "volume": "10",
    }
    row.update(updates)
    return row


class HistoricalOHLCVLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.temp_dir.name) / "candles.csv"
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

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_csv(
        self,
        rows: list[dict[str, str]],
        fieldnames: tuple[str, ...] | list[str] = REQUIRED_COLUMNS,
    ) -> None:
        with self.csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=fieldnames, extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(rows)

    def test_valid_file_returns_metadata_and_numeric_candles(self) -> None:
        rows = [
            _row("2025-01-01T00:00:00Z"),
            _row("2025-01-01T01:00:00Z", open="102", close="104"),
        ]
        self._write_csv(rows)

        loaded = load_ohlcv_csv(self.csv_path)

        self.assertEqual(loaded.symbol, "BTC/USDT")
        self.assertEqual(loaded.timeframe, "1h")
        self.assertEqual(tuple(loaded.candles.columns), REQUIRED_COLUMNS)
        self.assertEqual(len(loaded.candles), 2)
        self.assertTrue(loaded.gaps == ())
        self.assertTrue(all(loaded.candles[column].dtype.kind == "f" for column in (
            "open", "high", "low", "close", "volume"
        )))
        self.assertEqual(str(loaded.candles["timestamp"].dt.tz), "UTC")

    def test_offset_timestamps_are_normalized_to_utc(self) -> None:
        self._write_csv(
            [
                _row("2025-01-01T02:00:00+02:00"),
                _row("2025-01-01T03:00:00+02:00"),
            ]
        )

        loaded = load_ohlcv_csv(self.csv_path)

        self.assertEqual(
            loaded.candles["timestamp"].iloc[0].isoformat(),
            "2025-01-01T00:00:00+00:00",
        )
        self.assertEqual(
            loaded.candles["timestamp"].iloc[1].isoformat(),
            "2025-01-01T01:00:00+00:00",
        )

    def test_empty_csv_is_rejected(self) -> None:
        self.csv_path.write_text("", encoding="utf-8")

        with self.assertRaisesRegex(HistoricalDataError, "empty or has no header"):
            load_ohlcv_csv(self.csv_path)

    def test_csv_without_rows_is_rejected(self) -> None:
        self._write_csv([])

        with self.assertRaisesRegex(HistoricalDataError, "no OHLCV rows"):
            load_ohlcv_csv(self.csv_path)

    def test_missing_required_column_is_rejected(self) -> None:
        fields = [name for name in REQUIRED_COLUMNS if name != "volume"]
        self._write_csv([_row("2025-01-01T00:00:00Z")], fields)

        with self.assertRaisesRegex(HistoricalDataError, "volume"):
            load_ohlcv_csv(self.csv_path)

    def test_malformed_and_timezone_naive_timestamps_are_rejected(self) -> None:
        for timestamp, message in (
            ("not-a-timestamp", "unparseable timestamp"),
            ("2025-01-01T00:00:00", "must include a timezone"),
        ):
            with self.subTest(timestamp=timestamp):
                self._write_csv([_row(timestamp)])
                with self.assertRaisesRegex(HistoricalDataError, message):
                    load_ohlcv_csv(self.csv_path)

    def test_nan_and_infinite_values_are_rejected(self) -> None:
        for value in ("NaN", "Infinity", "-inf"):
            with self.subTest(value=value):
                self._write_csv(
                    [_row("2025-01-01T00:00:00Z", close=value)]
                )
                with self.assertRaisesRegex(HistoricalDataError, "non-finite"):
                    load_ohlcv_csv(self.csv_path)

    def test_invalid_ohlc_relationship_is_rejected(self) -> None:
        invalid_rows = (
            (_row("2025-01-01T00:00:00Z", high="101", close="102"), "high below"),
            (_row("2025-01-01T00:00:00Z", low="101"), "low above"),
        )
        for row, message in invalid_rows:
            with self.subTest(message=message):
                self._write_csv([row])
                with self.assertRaisesRegex(HistoricalDataError, message):
                    load_ohlcv_csv(self.csv_path)

    def test_non_positive_ohlc_prices_are_rejected(self) -> None:
        for column, value in (("open", "0"), ("high", "-1"), ("low", "0"), ("close", "-2")):
            with self.subTest(column=column):
                self._write_csv(
                    [_row("2025-01-01T00:00:00Z", **{column: value})]
                )
                with self.assertRaisesRegex(HistoricalDataError, "non-positive"):
                    load_ohlcv_csv(self.csv_path)

    def test_negative_volume_is_rejected(self) -> None:
        self._write_csv(
            [_row("2025-01-01T00:00:00Z", volume="-0.1")]
        )

        with self.assertRaisesRegex(HistoricalDataError, "negative volume"):
            load_ohlcv_csv(self.csv_path)

    def test_duplicate_timestamps_are_rejected(self) -> None:
        row = _row("2025-01-01T00:00:00Z")
        self._write_csv([row, row.copy()])

        with self.assertRaisesRegex(HistoricalDataError, "Duplicate candle timestamp"):
            load_ohlcv_csv(self.csv_path)

    def test_out_of_order_timestamps_are_rejected_without_sorting(self) -> None:
        self._write_csv(
            [
                _row("2025-01-01T01:00:00Z"),
                _row("2025-01-01T00:00:00Z"),
            ]
        )

        with self.assertRaisesRegex(HistoricalDataError, "out of order"):
            load_ohlcv_csv(self.csv_path)

    def test_gaps_are_rejected_by_default(self) -> None:
        self._write_csv(
            [
                _row("2025-01-01T00:00:00Z"),
                _row("2025-01-01T02:00:00Z"),
            ]
        )

        with self.assertRaisesRegex(HistoricalDataError, "1 interval gap"):
            load_ohlcv_csv(self.csv_path)

    def test_allow_gaps_returns_gap_metadata_without_filling(self) -> None:
        self._write_csv(
            [
                _row("2025-01-01T00:00:00Z"),
                _row("2025-01-01T03:00:00Z"),
            ]
        )

        loaded = load_ohlcv_csv(self.csv_path, allow_gaps=True)

        self.assertEqual(len(loaded.candles), 2)
        self.assertEqual(len(loaded.gaps), 1)
        self.assertEqual(loaded.gaps[0].missing_count, 2)
        self.assertEqual(
            loaded.gaps[0].after_timestamp.isoformat(),
            "2025-01-01T00:00:00+00:00",
        )
        self.assertEqual(
            loaded.gaps[0].before_timestamp.isoformat(),
            "2025-01-01T03:00:00+00:00",
        )

    def test_non_local_uri_is_rejected_without_network_access(self) -> None:
        with self.assertRaisesRegex(HistoricalDataError, "Only local filesystem"):
            load_ohlcv_csv("https://example.invalid/candles.csv")


if __name__ == "__main__":
    unittest.main()
