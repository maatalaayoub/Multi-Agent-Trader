"""Load and validate local historical OHLCV CSV files without network access.

The CSV schema is one symbol/timeframe per file, with these columns:
``symbol,timeframe,timestamp,open,high,low,close,volume``. Timestamps must
include a timezone offset (preferably ISO-8601 UTC, for example
``2025-01-01T00:00:00Z``) and represent candle open times. They are normalized
to UTC. Missing intervals are rejected unless ``allow_gaps=True``; in that
mode, gaps are returned as metadata and no rows are synthesized.
"""

import csv
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import IO
from urllib.parse import urlsplit

import pandas as pd


REQUIRED_COLUMNS = (
    "symbol",
    "timeframe",
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
)
NUMERIC_COLUMNS = ("open", "high", "low", "close", "volume")
_TIMEFRAME_PATTERN = re.compile(r"^(?P<count>[1-9]\d*)(?P<unit>[mhdw])$")
_WINDOWS_DRIVE_PATTERN = re.compile(r"^[A-Za-z]:[\\/]")


class HistoricalDataError(ValueError):
    """Raised when a local historical OHLCV file is invalid."""


@dataclass(frozen=True)
class CandleGap:
    """A missing run of candles between two timestamps in the input."""

    after_timestamp: pd.Timestamp
    before_timestamp: pd.Timestamp
    missing_count: int


@dataclass(frozen=True)
class HistoricalOHLCV:
    """Validated candles and any explicitly permitted missing intervals."""

    symbol: str
    timeframe: str
    candles: pd.DataFrame
    gaps: tuple[CandleGap, ...]


def load_ohlcv_csv(
    path: str | os.PathLike[str],
    *,
    allow_gaps: bool = False,
) -> HistoricalOHLCV:
    """Read one local symbol/timeframe series and validate every candle.

    Input order is preserved and must already be strictly chronological.
    By default, any missing timeframe interval raises ``HistoricalDataError``.
    Set ``allow_gaps=True`` to receive the gap locations in the result; gaps
    are never filled or interpolated.
    """
    source_path = _local_path(path)
    try:
        with source_path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows, fieldnames = _read_rows(stream, source_path)
    except OSError as error:
        raise HistoricalDataError(
            f"Unable to read local OHLCV CSV '{source_path}': {error.strerror or type(error).__name__}."
        ) from error

    missing_columns = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
    if missing_columns:
        raise HistoricalDataError(
            "CSV is missing required columns: " + ", ".join(missing_columns) + "."
        )
    if not rows:
        raise HistoricalDataError("CSV contains no OHLCV rows.")

    validated_rows = []
    for line_number, row in enumerate(rows, start=2):
        if None in row:
            raise HistoricalDataError(
                f"CSV line {line_number} has more values than header columns."
            )
        values = {name: row.get(name) for name in REQUIRED_COLUMNS}
        for name, value in values.items():
            if value is None or not value.strip():
                raise HistoricalDataError(
                    f"CSV line {line_number} has an empty required value for '{name}'."
                )

        symbol = values["symbol"].strip()
        timeframe = values["timeframe"].strip()
        timestamp = _parse_timestamp(values["timestamp"], line_number)
        numeric_values = {
            name: _parse_finite_number(values[name], name, line_number)
            for name in NUMERIC_COLUMNS
        }
        _validate_candle(numeric_values, line_number)
        validated_rows.append(
            {
                "symbol": symbol,
                "timeframe": timeframe,
                "timestamp": timestamp,
                **numeric_values,
            }
        )

    symbols = {row["symbol"] for row in validated_rows}
    if len(symbols) != 1:
        raise HistoricalDataError("CSV must contain exactly one non-empty symbol.")
    timeframes = {row["timeframe"] for row in validated_rows}
    if len(timeframes) != 1:
        raise HistoricalDataError("CSV must contain exactly one timeframe.")

    symbol = next(iter(symbols))
    timeframe = next(iter(timeframes))
    interval = _timeframe_interval(timeframe)
    timestamps = [row["timestamp"] for row in validated_rows]
    _validate_timestamp_order(timestamps)
    gaps = _find_gaps(timestamps, interval)
    if gaps and not allow_gaps:
        examples = "; ".join(
            f"{gap.missing_count} missing after {gap.after_timestamp.isoformat()} "
            f"before {gap.before_timestamp.isoformat()}"
            for gap in gaps[:3]
        )
        remaining = len(gaps) - 3
        suffix = f"; and {remaining} more gap(s)" if remaining > 0 else ""
        raise HistoricalDataError(
            f"CSV contains {len(gaps)} interval gap(s): {examples}{suffix}. "
            "Use allow_gaps=True to inspect gaps without filling them."
        )

    candles = pd.DataFrame(validated_rows, columns=REQUIRED_COLUMNS)
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
    return HistoricalOHLCV(
        symbol=symbol,
        timeframe=timeframe,
        candles=candles,
        gaps=tuple(gaps),
    )


def _local_path(path: str | os.PathLike[str]) -> Path:
    try:
        raw_path = os.fspath(path)
    except TypeError as error:
        raise HistoricalDataError("path must be a local filesystem path.") from error
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise HistoricalDataError("path must be a non-empty local filesystem path.")

    is_windows_drive = bool(_WINDOWS_DRIVE_PATTERN.match(raw_path))
    if (
        raw_path.startswith(("\\\\", "//"))
        or (urlsplit(raw_path).scheme and not is_windows_drive)
    ):
        raise HistoricalDataError("Only local filesystem paths are supported.")
    return Path(raw_path)


def _read_rows(
    stream: IO[str], source_path: Path
) -> tuple[list[dict[str | None, str | None]], list[str]]:
    try:
        reader = csv.DictReader(stream, strict=True)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise HistoricalDataError("CSV is empty or has no header row.")
        if len(set(fieldnames)) != len(fieldnames):
            raise HistoricalDataError("CSV header contains duplicate column names.")
        return list(reader), fieldnames
    except csv.Error as error:
        raise HistoricalDataError(
            f"Unable to parse local OHLCV CSV '{source_path}': {error}."
        ) from error


def _parse_timestamp(value: str, line_number: int) -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(value.strip())
    except (TypeError, ValueError, OverflowError) as error:
        raise HistoricalDataError(
            f"CSV line {line_number} has an unparseable timestamp."
        ) from error
    if pd.isna(timestamp):
        raise HistoricalDataError(
            f"CSV line {line_number} has an unparseable timestamp."
        )
    if timestamp.tzinfo is None:
        raise HistoricalDataError(
            f"CSV line {line_number} timestamp must include a timezone."
        )
    return timestamp.tz_convert("UTC")


def _parse_finite_number(value: str, name: str, line_number: int) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise HistoricalDataError(
            f"CSV line {line_number} has a non-numeric '{name}' value."
        ) from error
    if not math.isfinite(number):
        raise HistoricalDataError(
            f"CSV line {line_number} has a non-finite '{name}' value."
        )
    return number


def _validate_candle(values: dict[str, float], line_number: int) -> None:
    for name in ("open", "high", "low", "close"):
        if values[name] <= 0:
            raise HistoricalDataError(
                f"CSV line {line_number} has a non-positive '{name}' price."
            )
    if values["volume"] < 0:
        raise HistoricalDataError(
            f"CSV line {line_number} has negative volume."
        )
    if values["high"] < max(values["open"], values["close"], values["low"]):
        raise HistoricalDataError(
            f"CSV line {line_number} has high below an OHLC value."
        )
    if values["low"] > min(values["open"], values["close"], values["high"]):
        raise HistoricalDataError(
            f"CSV line {line_number} has low above an OHLC value."
        )


def _timeframe_interval(timeframe: str) -> pd.Timedelta:
    match = _TIMEFRAME_PATTERN.fullmatch(timeframe)
    if match is None:
        raise HistoricalDataError(
            f"Unsupported timeframe '{timeframe}'; use a fixed m, h, d, or w interval."
        )
    seconds_per_unit = {
        "m": 60,
        "h": 60 * 60,
        "d": 24 * 60 * 60,
        "w": 7 * 24 * 60 * 60,
    }
    count = int(match.group("count"))
    return pd.Timedelta(seconds=count * seconds_per_unit[match.group("unit")])


def _validate_timestamp_order(timestamps: list[pd.Timestamp]) -> None:
    seen = set()
    for timestamp in timestamps:
        if timestamp in seen:
            raise HistoricalDataError(
                f"Duplicate candle timestamp: {timestamp.isoformat()}."
            )
        seen.add(timestamp)

    for previous, current in zip(timestamps, timestamps[1:]):
        if current < previous:
            raise HistoricalDataError(
                "Candle timestamps are out of order; input is not sorted."
            )


def _find_gaps(
    timestamps: list[pd.Timestamp], interval: pd.Timedelta
) -> list[CandleGap]:
    gaps = []
    for previous, current in zip(timestamps, timestamps[1:]):
        elapsed = current - previous
        if elapsed % interval != pd.Timedelta(0):
            raise HistoricalDataError(
                f"Timestamps {previous.isoformat()} and {current.isoformat()} "
                "are not aligned to the timeframe interval."
            )
        missing_count = int(elapsed / interval) - 1
        if missing_count > 0:
            gaps.append(
                CandleGap(
                    after_timestamp=previous,
                    before_timestamp=current,
                    missing_count=missing_count,
                )
            )
    return gaps
