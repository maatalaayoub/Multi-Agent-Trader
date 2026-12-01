"""Causally replay validated local OHLCV candles as indicator snapshots.

CSV timestamps identify candle opens. Each replay decision is timestamped at
the candle close boundary (open timestamp plus timeframe); the candle is
included in that snapshot because its values are then fully known. Indicator
series are causal: each row's values use only that row and earlier candles.
"""

import math
from collections import deque
from collections.abc import Iterator
from typing import Any

import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD
from ta.volatility import AverageTrueRange

from .data import (
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
    HistoricalDataError,
    HistoricalOHLCV,
    _find_gaps,
    _timeframe_interval,
    _validate_candle,
    _validate_timestamp_order,
)


INDICATOR_COLUMNS = (
    "EMA_20",
    "EMA_50",
    "RSI_14",
    "MACD",
    "MACD_signal",
    "MACD_hist",
    "ATR_14",
)
_ATR_WINDOW = 14


class ReplayInputError(ValueError):
    """Raised when replay input is invalid, non-contiguous, or not ready."""


def replay_market_snapshots(
    historical_data: HistoricalOHLCV,
) -> Iterator[dict[str, Any]]:
    """Yield one JSON-serializable snapshot per completed historical candle.

    The input must be a validated, continuous ``HistoricalOHLCV`` series.
    Rows are never dropped as potentially forming: each local row is included
    only at its computed close boundary. Indicators are calculated once as
    causal time series; each snapshot uses values at its own row. Early
    snapshots carry ``None`` for unavailable indicators and ``ready=False``
    until all indicators are valid.
    """
    candles, interval = _validated_candles(historical_data)
    indicator_series = _calculate_indicator_series(candles)
    support_series = candles["low"].rolling(window=30, min_periods=1).min()
    resistance_series = candles["high"].rolling(window=30, min_periods=1).max()
    recent_rows = deque(maxlen=5)

    for index, row in enumerate(candles.itertuples(index=False)):
        recent_rows.append(
            (row.timestamp, row.open, row.high, row.low, row.close, row.volume)
        )
        indicators = _indicators_at(index, indicator_series)
        yield _format_snapshot(
            historical_data.symbol,
            historical_data.timeframe,
            interval,
            row.timestamp,
            row.close,
            indicators,
            _latest_number(support_series.iloc[index]),
            _latest_number(resistance_series.iloc[index]),
            list(recent_rows),
        )


def _validated_candles(
    historical_data: HistoricalOHLCV,
) -> tuple[pd.DataFrame, pd.Timedelta]:
    if not isinstance(historical_data, HistoricalOHLCV):
        raise ReplayInputError("Replay requires a HistoricalOHLCV data object.")
    if not isinstance(historical_data.symbol, str) or not historical_data.symbol.strip():
        raise ReplayInputError("Replay data must have a non-empty symbol.")
    if not isinstance(historical_data.timeframe, str) or not historical_data.timeframe.strip():
        raise ReplayInputError("Replay data must have a non-empty timeframe.")
    if historical_data.gaps:
        raise ReplayInputError(
            "Replay requires continuous candles; input contains recorded gaps."
        )

    frame = historical_data.candles
    if not isinstance(frame, pd.DataFrame):
        raise ReplayInputError("Replay candles must be a pandas DataFrame.")
    missing_columns = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
    if missing_columns:
        raise ReplayInputError(
            "Replay candles are missing required columns: "
            + ", ".join(missing_columns)
            + "."
        )
    if frame.empty:
        raise ReplayInputError("Replay requires at least one candle.")

    normalized_rows = []
    timestamps = []
    for row_number, (_, row) in enumerate(frame.iterrows(), start=2):
        if row["symbol"] != historical_data.symbol:
            raise ReplayInputError(
                f"Replay row {row_number} symbol does not match the data metadata."
            )
        if row["timeframe"] != historical_data.timeframe:
            raise ReplayInputError(
                f"Replay row {row_number} timeframe does not match the data metadata."
            )
        timestamp = _utc_timestamp(row["timestamp"], row_number)
        values = {}
        for column in NUMERIC_COLUMNS:
            raw_value = row[column]
            if isinstance(raw_value, bool):
                raise ReplayInputError(
                    f"Replay row {row_number} has invalid '{column}' data."
                )
            try:
                number = float(raw_value)
            except (TypeError, ValueError, OverflowError) as error:
                raise ReplayInputError(
                    f"Replay row {row_number} has invalid '{column}' data."
                ) from error
            if not math.isfinite(number):
                raise ReplayInputError(
                    f"Replay row {row_number} has non-finite '{column}' data."
                )
            values[column] = number
        try:
            _validate_candle(values, row_number)
        except HistoricalDataError as error:
            raise ReplayInputError(str(error)) from error

        timestamps.append(timestamp)
        normalized_rows.append(
            {
                "symbol": historical_data.symbol,
                "timeframe": historical_data.timeframe,
                "timestamp": timestamp,
                **values,
            }
        )

    try:
        _validate_timestamp_order(timestamps)
        interval = _timeframe_interval(historical_data.timeframe)
        gaps = _find_gaps(timestamps, interval)
    except HistoricalDataError as error:
        raise ReplayInputError(str(error)) from error
    if gaps:
        raise ReplayInputError(
            f"Replay requires continuous candles; found {len(gaps)} interval gap(s)."
        )

    return pd.DataFrame(normalized_rows, columns=REQUIRED_COLUMNS), interval


def _utc_timestamp(value: Any, row_number: int) -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ReplayInputError(
            f"Replay row {row_number} has an invalid timestamp."
        ) from error
    if pd.isna(timestamp) or timestamp.tzinfo is None:
        raise ReplayInputError(
            f"Replay row {row_number} timestamp must be timezone-aware."
        )
    return timestamp.tz_convert("UTC")


def _snapshot(
    symbol: str,
    timeframe: str,
    history: pd.DataFrame,
    interval: pd.Timedelta,
) -> dict[str, Any]:
    indicators = _calculate_indicators(history)
    support = _latest_number(
        history["low"].rolling(window=30, min_periods=1).min().iloc[-1]
    )
    resistance = _latest_number(
        history["high"].rolling(window=30, min_periods=1).max().iloc[-1]
    )
    ready = all(indicators[name] is not None for name in INDICATOR_COLUMNS)
    ready = ready and support is not None and resistance is not None

    latest = history.iloc[-1]
    candle_open = latest["timestamp"]
    decision_time = candle_open + interval
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "timestamp_convention": "candle_close_utc",
        "candle_open_timestamp": _format_timestamp(candle_open),
        "decision_timestamp": _format_timestamp(decision_time),
        "last_closed_timestamp": _format_timestamp(decision_time),
        "last_close_price": round(float(latest["close"]), 8),
        "indicators": indicators,
        "support_resistance": {
            "support": round(support, 8) if support is not None else None,
            "resistance": round(resistance, 8) if resistance is not None else None,
        },
        "recent_candles": [
            {
                "open_timestamp": _format_timestamp(row["timestamp"]),
                "close_timestamp": _format_timestamp(row["timestamp"] + interval),
                "open": round(float(row["open"]), 8),
                "high": round(float(row["high"]), 8),
                "low": round(float(row["low"]), 8),
                "close": round(float(row["close"]), 8),
                "volume": round(float(row["volume"]), 8),
            }
            for _, row in history.tail(5).iterrows()
        ],
        "ready": ready,
        "readiness": "ready" if ready else "warming_up",
    }


def _format_snapshot(
    symbol: str,
    timeframe: str,
    interval: pd.Timedelta,
    candle_open: pd.Timestamp,
    close: float,
    indicators: dict[str, float | None],
    support: float | None,
    resistance: float | None,
    recent_rows: list[tuple[Any, float, float, float, float, float]],
) -> dict[str, Any]:
    ready = all(indicators[name] is not None for name in INDICATOR_COLUMNS)
    ready = ready and support is not None and resistance is not None
    decision_time = candle_open + interval
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "timestamp_convention": "candle_close_utc",
        "candle_open_timestamp": _format_timestamp(candle_open),
        "decision_timestamp": _format_timestamp(decision_time),
        "last_closed_timestamp": _format_timestamp(decision_time),
        "last_close_price": round(float(close), 8),
        "indicators": indicators,
        "support_resistance": {
            "support": round(support, 8) if support is not None else None,
            "resistance": round(resistance, 8) if resistance is not None else None,
        },
        "recent_candles": [
            {
                "open_timestamp": _format_timestamp(row[0]),
                "close_timestamp": _format_timestamp(row[0] + interval),
                "open": round(float(row[1]), 8),
                "high": round(float(row[2]), 8),
                "low": round(float(row[3]), 8),
                "close": round(float(row[4]), 8),
                "volume": round(float(row[5]), 8),
            }
            for row in recent_rows
        ],
        "ready": ready,
        "readiness": "ready" if ready else "warming_up",
    }


def _calculate_indicator_series(
    history: pd.DataFrame,
) -> dict[str, pd.Series | None]:
    close = history["close"]
    macd = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    atr = (
        AverageTrueRange(
            high=history["high"],
            low=history["low"],
            close=close,
            window=_ATR_WINDOW,
        ).average_true_range()
        if len(history) >= _ATR_WINDOW
        else None
    )
    return {
        "EMA_20": EMAIndicator(close=close, window=20).ema_indicator(),
        "EMA_50": EMAIndicator(close=close, window=50).ema_indicator(),
        "RSI_14": RSIIndicator(close=close, window=14).rsi(),
        "MACD": macd.macd(),
        "MACD_signal": macd.macd_signal(),
        "MACD_hist": macd.macd_diff(),
        "ATR_14": atr,
    }


def _indicators_at(
    index: int,
    indicator_series: dict[str, pd.Series | None],
) -> dict[str, float | None]:
    indicators: dict[str, float | None] = {}
    for name in INDICATOR_COLUMNS:
        values = indicator_series[name]
        if values is None or (name == "ATR_14" and index < _ATR_WINDOW - 1):
            value = None
        else:
            value = values.iloc[index]
        indicators[name] = _round_indicator(value, name)
    return indicators


def _calculate_indicators(history: pd.DataFrame) -> dict[str, float | None]:
    close = history["close"]
    macd = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    values = {
        "EMA_20": EMAIndicator(close=close, window=20).ema_indicator().iloc[-1],
        "EMA_50": EMAIndicator(close=close, window=50).ema_indicator().iloc[-1],
        "RSI_14": RSIIndicator(close=close, window=14).rsi().iloc[-1],
        "MACD": macd.macd().iloc[-1],
        "MACD_signal": macd.macd_signal().iloc[-1],
        "MACD_hist": macd.macd_diff().iloc[-1],
        "ATR_14": None,
    }
    if len(history) >= _ATR_WINDOW:
        values["ATR_14"] = AverageTrueRange(
            high=history["high"],
            low=history["low"],
            close=close,
            window=_ATR_WINDOW,
        ).average_true_range().iloc[-1]

    return {
        name: _round_indicator(value, name)
        for name, value in values.items()
    }


def _round_indicator(value: Any, name: str) -> float | None:
    number = _latest_number(value)
    if number is None:
        return None
    return round(number, 2 if name == "RSI_14" else 6)


def _latest_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _format_timestamp(timestamp: pd.Timestamp) -> str:
    return timestamp.isoformat().replace("+00:00", "Z")
