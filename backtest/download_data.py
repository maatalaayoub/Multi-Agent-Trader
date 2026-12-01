"""Download public Binance Spot OHLCV candles to a validated local CSV."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

import requests

from .data import HistoricalDataError, REQUIRED_COLUMNS, load_ohlcv_csv


BINANCE_KLINES_ENDPOINT = "https://api.binance.com/api/v3/klines"
SCHEMA_VERSION = "1.0"
MAX_PAGE_SIZE = 1000
MAX_ATTEMPTS = 4
PAGE_DELAY_SECONDS = 0.25
REQUEST_TIMEOUT = (5, 20)
_RETRY_BACKOFF_SECONDS = 0.5
_SUPPORTED_INTERVALS = frozenset(
    {
        "1m",
        "3m",
        "5m",
        "15m",
        "30m",
        "1h",
        "2h",
        "4h",
        "6h",
        "8h",
        "12h",
        "1d",
        "3d",
        "1w",
    }
)
_SYMBOL_PATTERN = re.compile(r"^[A-Z0-9]+/[A-Z0-9]+$")
_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class DownloadDataError(ValueError):
    """Raised when public candle data cannot be safely downloaded or saved."""


def download_candles(
    *,
    symbol: str,
    timeframe: str,
    start: datetime,
    end: datetime,
    retrieved_at: datetime,
    session: Any | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, str]]:
    """Fetch closed candles whose open times fall in ``[start, end)``."""
    normalized_symbol = _validate_symbol(symbol)
    if timeframe not in _SUPPORTED_INTERVALS:
        raise DownloadDataError(
            "Unsupported Binance timeframe; choose a supported fixed interval "
            "such as 1h or 1d."
        )
    start = _utc_datetime(start, "start")
    end = _utc_datetime(end, "end")
    retrieved_at = _utc_datetime(retrieved_at, "retrieved_at")
    if start >= end:
        raise DownloadDataError("UTC start must be earlier than UTC end.")
    if end > retrieved_at:
        raise DownloadDataError("UTC end must not be later than retrieval time.")

    start_ms = _epoch_milliseconds(start)
    end_ms = _epoch_milliseconds(end)
    retrieved_ms = _epoch_milliseconds(retrieved_at)
    client = session if session is not None else requests.Session()
    owns_session = session is None
    downloaded: list[dict[str, str]] = []
    cursor_ms = start_ms
    previous_open_ms: int | None = None

    try:
        while cursor_ms < end_ms:
            payload = _request_page(
                client,
                {
                    "symbol": normalized_symbol.replace("/", ""),
                    "interval": timeframe,
                    "startTime": cursor_ms,
                    "endTime": end_ms - 1,
                    "limit": MAX_PAGE_SIZE,
                },
                sleep=sleep,
            )
            if not payload:
                break

            page_open_times = []
            for raw_candle in payload:
                if not isinstance(raw_candle, list) or len(raw_candle) < 7:
                    raise DownloadDataError(
                        "Binance returned a malformed OHLCV candle."
                    )
                open_ms = _timestamp_milliseconds(raw_candle[0], "open time")
                close_ms = _timestamp_milliseconds(raw_candle[6], "close time")
                if close_ms < open_ms:
                    raise DownloadDataError(
                        "Binance returned a candle with an invalid time range."
                    )
                if open_ms < cursor_ms:
                    raise DownloadDataError(
                        "Binance returned candles outside the requested page order."
                    )
                if previous_open_ms is not None and open_ms <= previous_open_ms:
                    raise DownloadDataError(
                        "Binance returned duplicate or out-of-order candle timestamps."
                    )
                previous_open_ms = open_ms
                page_open_times.append(open_ms)

                if (
                    open_ms < start_ms
                    or open_ms >= end_ms
                    or close_ms >= retrieved_ms
                ):
                    continue
                downloaded.append(
                    {
                        "symbol": normalized_symbol,
                        "timeframe": timeframe,
                        "timestamp": _format_epoch_milliseconds(open_ms),
                        "open": _numeric_text(raw_candle[1], "open"),
                        "high": _numeric_text(raw_candle[2], "high"),
                        "low": _numeric_text(raw_candle[3], "low"),
                        "close": _numeric_text(raw_candle[4], "close"),
                        "volume": _numeric_text(raw_candle[5], "volume"),
                    }
                )

            last_open_ms = page_open_times[-1]
            next_cursor_ms = last_open_ms + 1
            if next_cursor_ms <= cursor_ms:
                raise DownloadDataError("Binance pagination did not advance.")
            if len(payload) < MAX_PAGE_SIZE or next_cursor_ms >= end_ms:
                break
            cursor_ms = next_cursor_ms
            sleep(PAGE_DELAY_SECONDS)
    finally:
        if owns_session:
            client.close()

    if not downloaded:
        raise DownloadDataError(
            "Binance returned no fully closed candles in the requested UTC range."
        )
    return downloaded


def main(
    argv: list[str] | None = None,
    *,
    session: Any | None = None,
    now: datetime | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download public Binance Spot OHLCV candles to a local CSV. "
            "No credentials or account endpoints are used."
        )
    )
    parser.add_argument("--symbol", default="BTC/USDT", help="Spot symbol (default: BTC/USDT).")
    parser.add_argument("--timeframe", default="1h", help="Binance interval (default: 1h).")
    parser.add_argument(
        "--start",
        help="Inclusive UTC start timestamp (ISO-8601); defaults to two calendar years before --end.",
    )
    parser.add_argument(
        "--end",
        help="Exclusive UTC end timestamp (ISO-8601); defaults to the current UTC time.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="New local .csv output path; a .csv.manifest.json file is also written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing CSV or manifest.",
    )
    args = parser.parse_args(argv)

    try:
        retrieved_at = _utc_datetime(
            now if now is not None else datetime.now(timezone.utc),
            "retrieval time",
        )
        end = _parse_utc_argument(args.end, "end") if args.end else retrieved_at
        start = (
            _parse_utc_argument(args.start, "start")
            if args.start
            else _subtract_calendar_years(end, 2)
        )
        start = _utc_datetime(start, "start")
        end = _utc_datetime(end, "end")
        if start >= end:
            raise DownloadDataError("UTC start must be earlier than UTC end.")
        if end > retrieved_at:
            raise DownloadDataError("UTC end must not be later than retrieval time.")

        output_path = _local_csv_path(args.output)
        manifest_path = Path(str(output_path) + ".manifest.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not args.overwrite and (output_path.exists() or manifest_path.exists()):
            raise DownloadDataError(
                "Output CSV or manifest already exists; choose a new path or pass --overwrite."
            )

        print(
            f"Downloading public Binance Spot {args.symbol} {args.timeframe} "
            f"UTC range [{_format_utc(start)}, {_format_utc(end)})."
        )
        candles = download_candles(
            symbol=args.symbol,
            timeframe=args.timeframe,
            start=start,
            end=end,
            retrieved_at=retrieved_at,
            session=session,
            sleep=sleep,
        )
        csv_bytes = _serialize_csv(candles)
        checksum = hashlib.sha256(csv_bytes).hexdigest()

        staged_csv = _stage_file(output_path.parent, csv_bytes, suffix=".csv")
        staged_manifest: Path | None = None
        try:
            validated = load_ohlcv_csv(staged_csv)
            if (
                validated.symbol != _validate_symbol(args.symbol)
                or validated.timeframe != args.timeframe
                or len(validated.candles) != len(candles)
                or validated.gaps
            ):
                raise DownloadDataError(
                    "Downloaded candles failed local OHLCV validation."
                )
            manifest = {
                "source_endpoint": BINANCE_KLINES_ENDPOINT,
                "symbol": validated.symbol,
                "timeframe": validated.timeframe,
                "utc_start": _format_utc(start),
                "utc_end": _format_utc(end),
                "range_semantics": "candle open timestamps in [utc_start, utc_end)",
                "retrieved_at": _format_utc(retrieved_at),
                "row_count": len(validated.candles),
                "schema_version": SCHEMA_VERSION,
                "sha256_checksum": checksum,
                "closed_candles_only": True,
            }
            manifest_bytes = (
                json.dumps(manifest, indent=2, sort_keys=True) + "\n"
            ).encode("utf-8")
            staged_manifest = _stage_file(
                output_path.parent,
                manifest_bytes,
                suffix=".manifest.json",
            )
            _publish_files(
                staged_csv,
                staged_manifest,
                output_path,
                manifest_path,
                overwrite=args.overwrite,
            )
        finally:
            _remove_if_present(staged_csv)
            if staged_manifest is not None:
                _remove_if_present(staged_manifest)

        print(
            f"Validated {len(candles)} closed candles; wrote "
            f"{output_path.name} and {manifest_path.name}."
        )
        return 0
    except (DownloadDataError, HistoricalDataError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _request_page(
    session: Any,
    params: Mapping[str, Any],
    *,
    sleep: Callable[[float], None],
) -> list[Any]:
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = session.get(
                BINANCE_KLINES_ENDPOINT,
                params=dict(params),
                timeout=REQUEST_TIMEOUT,
            )
        except requests.RequestException as error:
            if attempt == MAX_ATTEMPTS - 1:
                raise DownloadDataError(
                    "Public Binance request failed after bounded retries."
                ) from error
            sleep(_RETRY_BACKOFF_SECONDS * (2**attempt))
            continue

        status = getattr(response, "status_code", None)
        if status == 429 or (isinstance(status, int) and 500 <= status <= 599):
            if attempt == MAX_ATTEMPTS - 1:
                raise DownloadDataError(
                    f"Public Binance endpoint returned HTTP {status} after bounded retries."
                )
            delay = _retry_delay(response, attempt)
            if delay is None:
                raise DownloadDataError(
                    "Public Binance retry delay is invalid or exceeds the "
                    "30-second safety limit; stopping without retrying."
                )
            sleep(delay)
            continue
        if status != 200:
            raise DownloadDataError(
                f"Public Binance endpoint returned HTTP {status}."
            )
        try:
            payload = response.json()
        except ValueError as error:
            raise DownloadDataError(
                "Public Binance endpoint returned invalid JSON."
            ) from error
        if not isinstance(payload, list):
            raise DownloadDataError(
                "Public Binance endpoint returned an unexpected response schema."
            )
        return payload
    raise DownloadDataError("Public Binance request failed after bounded retries.")


def _retry_delay(response: Any, attempt: int) -> float | None:
    headers = getattr(response, "headers", {})
    retry_after = headers.get("Retry-After") if isinstance(headers, Mapping) else None
    if retry_after is not None:
        try:
            delay = float(retry_after)
        except (TypeError, ValueError, OverflowError):
            try:
                retry_at = parsedate_to_datetime(str(retry_after))
                retry_at = _utc_datetime(retry_at, "Retry-After")
                delay = (retry_at - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError, DownloadDataError):
                return None
        if not math.isfinite(delay) or delay < 0 or delay > 30:
            return None
        return delay
    return _RETRY_BACKOFF_SECONDS * (2**attempt)


def _validate_symbol(symbol: str) -> str:
    if not isinstance(symbol, str):
        raise DownloadDataError("Symbol must use BASE/QUOTE form, for example BTC/USDT.")
    normalized = symbol.upper()
    if _SYMBOL_PATTERN.fullmatch(normalized) is None:
        raise DownloadDataError("Symbol must use BASE/QUOTE form, for example BTC/USDT.")
    return normalized


def _parse_utc_argument(value: str, label: str) -> datetime:
    if not isinstance(value, str):
        raise DownloadDataError(f"UTC {label} must be an ISO-8601 timestamp.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise DownloadDataError(
            f"UTC {label} must be an ISO-8601 timestamp."
        ) from error
    return _utc_datetime(parsed, label)


def _utc_datetime(value: datetime, label: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise DownloadDataError(f"{label} must include an explicit UTC timezone.")
    if value.utcoffset() != timedelta(0):
        raise DownloadDataError(f"{label} must use UTC (Z or +00:00).")
    return value.astimezone(timezone.utc)


def _subtract_calendar_years(value: datetime, years: int) -> datetime:
    try:
        return value.replace(year=value.year - years)
    except ValueError:
        return value.replace(year=value.year - years, day=28)


def _local_csv_path(value: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise DownloadDataError("Output must be a non-empty local CSV path.")
    is_windows_drive = len(value) >= 3 and value[1:3] in {":\\", ":/"}
    if (
        value.startswith(("\\\\", "//"))
        or (urlsplit(value).scheme and not is_windows_drive)
    ):
        raise DownloadDataError("Output must be a local filesystem path.")
    path = Path(value).expanduser()
    if path.suffix.lower() != ".csv":
        raise DownloadDataError("Output path must end with .csv.")
    return path


def _timestamp_milliseconds(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise DownloadDataError(f"Binance returned an invalid candle {label}.")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise DownloadDataError(
            f"Binance returned an invalid candle {label}."
        ) from error
    if parsed < 0 or str(parsed) != str(value).strip():
        raise DownloadDataError(f"Binance returned an invalid candle {label}.")
    return parsed


def _numeric_text(value: Any, label: str) -> str:
    if isinstance(value, bool):
        raise DownloadDataError(f"Binance returned an invalid candle {label}.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise DownloadDataError(
            f"Binance returned an invalid candle {label}."
        ) from error
    if not math.isfinite(number):
        raise DownloadDataError(f"Binance returned an invalid candle {label}.")
    return str(value)


def _epoch_milliseconds(value: datetime) -> int:
    return int((value - _UTC_EPOCH).total_seconds() * 1000)


def _format_epoch_milliseconds(value: int) -> str:
    timestamp = _UTC_EPOCH + timedelta(milliseconds=value)
    return timestamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _format_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def _serialize_csv(candles: list[dict[str, str]]) -> bytes:
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(
        stream,
        fieldnames=REQUIRED_COLUMNS,
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()
    writer.writerows(candles)
    return stream.getvalue().encode("utf-8")


def _stage_file(directory: Path, content: bytes, *, suffix: str) -> Path:
    with tempfile.NamedTemporaryFile(
        mode="wb",
        prefix=".binance-download-",
        suffix=suffix,
        dir=directory,
        delete=False,
    ) as staged:
        staged.write(content)
        return Path(staged.name)


def _publish_files(
    staged_csv: Path,
    staged_manifest: Path,
    output_path: Path,
    manifest_path: Path,
    *,
    overwrite: bool,
) -> None:
    if overwrite:
        os.replace(staged_csv, output_path)
        os.replace(staged_manifest, manifest_path)
        return

    csv_created = False
    manifest_created = False
    try:
        with output_path.open("xb") as output:
            csv_created = True
            output.write(staged_csv.read_bytes())
        with manifest_path.open("xb") as output:
            manifest_created = True
            output.write(staged_manifest.read_bytes())
    except OSError:
        if manifest_created:
            _remove_if_present(manifest_path)
        if csv_created:
            _remove_if_present(output_path)
        raise


def _remove_if_present(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    raise SystemExit(main())
