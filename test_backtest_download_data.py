"""Offline tests for public Binance OHLCV downloading."""

import hashlib
import json
import socket
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from unit_test_support import isolate_test_environment

isolate_test_environment()

from backtest.data import REQUIRED_COLUMNS, load_ohlcv_csv
from backtest.download_data import (
    BINANCE_KLINES_ENDPOINT,
    MAX_ATTEMPTS,
    PAGE_DELAY_SECONDS,
    DownloadDataError,
    download_candles,
    main,
)


UTC = timezone.utc
START = datetime(2025, 1, 1, tzinfo=UTC)
RETRIEVED_AT = START + timedelta(hours=3, minutes=30)


def _milliseconds(value: datetime) -> int:
    return int(value.timestamp() * 1000)


def _kline(open_time: datetime) -> list[object]:
    open_ms = _milliseconds(open_time)
    return [
        open_ms,
        "100.0",
        "105.0",
        "98.0",
        "102.0",
        "10.0",
        open_ms + 3_599_999,
        "1020.0",
        12,
        "5.0",
        "510.0",
        "0",
    ]


class _Response:
    def __init__(
        self,
        payload: object,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def json(self) -> object:
        return self.payload


class _Session:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict[str, object], dict[str, object]]] = []
        self.closed = False

    def get(self, url: str, **kwargs: object) -> _Response:
        self.calls.append((url, kwargs["params"], kwargs))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response

    def close(self) -> None:
        self.closed = True


class PublicBinanceDownloadTests(unittest.TestCase):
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
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def _arguments(self, output: Path, *extra: str) -> list[str]:
        return [
            "--symbol",
            "BTC/USDT",
            "--timeframe",
            "1h",
            "--start",
            "2025-01-01T00:00:00Z",
            "--end",
            "2025-01-01T03:30:00Z",
            "--output",
            str(output),
            *extra,
        ]

    def test_cli_writes_closed_validated_csv_and_checksummed_manifest(self) -> None:
        output = self.root / "candles.csv"
        session = _Session(
            [
                _Response(
                    [
                        _kline(START),
                        _kline(START + timedelta(hours=1)),
                        _kline(START + timedelta(hours=2)),
                        _kline(START + timedelta(hours=3)),
                    ]
                )
            ]
        )
        stdout = []
        with patch("builtins.print", side_effect=lambda *args, **kwargs: stdout.append(args)):
            result = main(
                self._arguments(output),
                session=session,
                now=RETRIEVED_AT,
                sleep=Mock(),
            )

        self.assertEqual(result, 0)
        self.assertEqual(len(session.calls), 1)
        url, params, options = session.calls[0]
        self.assertEqual(url, BINANCE_KLINES_ENDPOINT)
        self.assertEqual(params["symbol"], "BTCUSDT")
        self.assertEqual(params["interval"], "1h")
        self.assertEqual(params["limit"], 1000)
        self.assertEqual(options["timeout"], (5, 20))
        self.assertNotIn("apiKey", options)
        self.assertNotIn("X-MBX-APIKEY", options)

        loaded = load_ohlcv_csv(output)
        self.assertEqual(tuple(loaded.candles.columns), REQUIRED_COLUMNS)
        self.assertEqual(len(loaded.candles), 3)
        self.assertEqual(str(loaded.candles["timestamp"].dt.tz), "UTC")
        self.assertEqual(
            loaded.candles["timestamp"].iloc[-1].isoformat(),
            "2025-01-01T02:00:00+00:00",
        )

        manifest_path = Path(str(output) + ".manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["source_endpoint"], BINANCE_KLINES_ENDPOINT)
        self.assertEqual(manifest["symbol"], "BTC/USDT")
        self.assertEqual(manifest["timeframe"], "1h")
        self.assertEqual(manifest["utc_start"], "2025-01-01T00:00:00Z")
        self.assertEqual(manifest["utc_end"], "2025-01-01T03:30:00Z")
        self.assertEqual(manifest["retrieved_at"], "2025-01-01T03:30:00Z")
        self.assertEqual(manifest["row_count"], 3)
        self.assertEqual(manifest["schema_version"], "1.0")
        self.assertTrue(manifest["closed_candles_only"])
        self.assertEqual(
            manifest["sha256_checksum"],
            hashlib.sha256(output.read_bytes()).hexdigest(),
        )
        self.assertTrue(any("UTC range" in str(line) for line in stdout))

    def test_pagination_advances_cursor_and_waits_between_pages(self) -> None:
        times = [START + timedelta(hours=index) for index in range(1001)]
        session = _Session(
            [
                _Response([_kline(value) for value in times[:1000]]),
                _Response([_kline(times[1000])]),
            ]
        )
        sleep = Mock()
        end = START + timedelta(hours=1001)

        candles = download_candles(
            symbol="BTC/USDT",
            timeframe="1h",
            start=START,
            end=end,
            retrieved_at=end + timedelta(hours=1),
            session=session,
            sleep=sleep,
        )

        self.assertEqual(len(candles), 1001)
        self.assertEqual(len(session.calls), 2)
        first_params = session.calls[0][1]
        second_params = session.calls[1][1]
        self.assertEqual(first_params["startTime"], _milliseconds(START))
        self.assertEqual(
            second_params["startTime"],
            _milliseconds(times[999]) + 1,
        )
        sleep.assert_called_once_with(PAGE_DELAY_SECONDS)

    def test_default_period_is_two_calendar_years_and_prints_utc_range(self) -> None:
        now = datetime(2025, 1, 1, tzinfo=UTC)
        session = _Session([_Response([])])
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = main(
                ["--output", str(self.root / "empty.csv")],
                session=session,
                now=now,
                sleep=Mock(),
            )

        self.assertEqual(result, 2)
        self.assertIn("[2023-01-01T00:00:00Z, 2025-01-01T00:00:00Z)", stdout.getvalue())
        self.assertIn("no fully closed candles", stderr.getvalue())
        self.assertEqual(session.calls[0][1]["symbol"], "BTCUSDT")
        self.assertEqual(session.calls[0][1]["interval"], "1h")
        self.assertEqual(session.calls[0][1]["startTime"], _milliseconds(
            datetime(2023, 1, 1, tzinfo=UTC)
        ))
        self.assertEqual(session.calls[0][1]["endTime"], _milliseconds(now) - 1)

    def test_transient_http_errors_retry_only_a_bounded_number_of_times(self) -> None:
        session = _Session(
            [_Response([], status_code=500) for _ in range(MAX_ATTEMPTS)]
        )
        sleep = Mock()

        with self.assertRaisesRegex(DownloadDataError, "bounded retries"):
            download_candles(
                symbol="BTC/USDT",
                timeframe="1h",
                start=START,
                end=START + timedelta(hours=1),
                retrieved_at=START + timedelta(hours=2),
                session=session,
                sleep=sleep,
            )

        self.assertEqual(len(session.calls), MAX_ATTEMPTS)
        self.assertEqual(sleep.call_count, MAX_ATTEMPTS - 1)

    def test_retry_after_is_honored_or_rejected_without_early_retry(self) -> None:
        session = _Session(
            [
                _Response([], status_code=429, headers={"Retry-After": "2"}),
                _Response([_kline(START)]),
            ]
        )
        sleep = Mock()
        candles = download_candles(
            symbol="BTC/USDT",
            timeframe="1h",
            start=START,
            end=START + timedelta(hours=1),
            retrieved_at=START + timedelta(hours=2),
            session=session,
            sleep=sleep,
        )
        self.assertEqual(len(candles), 1)
        sleep.assert_called_once_with(2.0)

        rejected_session = _Session(
            [_Response([], status_code=429, headers={"Retry-After": "60"})]
        )
        rejected_sleep = Mock()
        with self.assertRaisesRegex(DownloadDataError, "30-second safety limit"):
            download_candles(
                symbol="BTC/USDT",
                timeframe="1h",
                start=START,
                end=START + timedelta(hours=1),
                retrieved_at=START + timedelta(hours=2),
                session=rejected_session,
                sleep=rejected_sleep,
            )
        self.assertEqual(len(rejected_session.calls), 1)
        rejected_sleep.assert_not_called()

    def test_empty_malformed_duplicate_and_gapped_data_fail_without_outputs(self) -> None:
        cases = (
            ([], "no fully closed candles"),
            ([[1, "100", "bad"]], "malformed OHLCV candle"),
            ([_kline(START), _kline(START)], "duplicate or out-of-order"),
            (
                [_kline(START), _kline(START + timedelta(hours=2))],
                "interval gap",
            ),
            (
                [
                    [
                        _milliseconds(START),
                        "100",
                        "99",
                        "98",
                        "102",
                        "10",
                        _milliseconds(START + timedelta(hours=1))
                        - 1,
                    ]
                ],
                "high below",
            ),
        )
        for index, (payload, message) in enumerate(cases):
            with self.subTest(message=message):
                output = self.root / f"invalid-{index}.csv"
                result = main(
                    self._arguments(output),
                    session=_Session([_Response(payload)]),
                    now=RETRIEVED_AT,
                    sleep=Mock(),
                )
                self.assertEqual(result, 2)
                self.assertFalse(output.exists())
                self.assertFalse(Path(str(output) + ".manifest.json").exists())

    def test_existing_outputs_are_refused_before_any_request(self) -> None:
        output = self.root / "existing.csv"
        output.write_text("preserve", encoding="utf-8")
        session = _Session([_Response([_kline(START)])])

        result = main(
            self._arguments(output),
            session=session,
            now=RETRIEVED_AT,
            sleep=Mock(),
        )

        self.assertEqual(result, 2)
        self.assertEqual(session.calls, [])
        self.assertEqual(output.read_text(encoding="utf-8"), "preserve")

    def test_overwrite_requires_flag_and_replaces_csv_and_manifest(self) -> None:
        output = self.root / "replace.csv"
        manifest_path = Path(str(output) + ".manifest.json")
        output.write_text("old csv", encoding="utf-8")
        manifest_path.write_text("old manifest", encoding="utf-8")
        session = _Session(
            [
                _Response(
                    [
                        _kline(START),
                        _kline(START + timedelta(hours=1)),
                    ]
                )
            ]
        )

        result = main(
            self._arguments(output, "--overwrite"),
            session=session,
            now=RETRIEVED_AT,
            sleep=Mock(),
        )

        self.assertEqual(result, 0)
        self.assertEqual(len(load_ohlcv_csv(output).candles), 2)
        self.assertEqual(
            json.loads(manifest_path.read_text(encoding="utf-8"))["row_count"],
            2,
        )


if __name__ == "__main__":
    unittest.main()
