"""Fetch closed Binance candles and calculate local technical indicators."""

import math
from typing import Any

import ccxt
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD
from ta.volatility import AverageTrueRange

from config import DEFAULT_SYMBOL, DEFAULT_TIMEFRAME, USE_TESTNET


OHLCV_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close", "volume"]
INDICATOR_COLUMNS = [
    "EMA_20",
    "EMA_50",
    "RSI_14",
    "MACD",
    "MACD_signal",
    "MACD_hist",
    "ATR_14",
]


class MarketDataError(RuntimeError):
    """Raised when market candles cannot be fetched or processed."""


def fetch_market_data(
    symbol: str | None = None,
    timeframe: str | None = None,
    limit: int = 200,
) -> pd.DataFrame:
    """Fetch OHLCV as a UTC-indexed frame, excluding the forming candle."""
    symbol = symbol or DEFAULT_SYMBOL
    timeframe = timeframe or DEFAULT_TIMEFRAME
    if not symbol.strip():
        raise ValueError("symbol must not be empty")
    if not timeframe.strip():
        raise ValueError("timeframe must not be empty")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 2:
        raise ValueError("limit must be an integer of at least 2")

    try:
        exchange = ccxt.binance({"enableRateLimit": True})
        if USE_TESTNET:
            exchange.set_sandbox_mode(True)
        candles = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
    except ccxt.BaseError as error:
        raise MarketDataError(
            f"Unable to fetch Binance OHLCV data ({type(error).__name__})."
        ) from error

    if not candles:
        raise MarketDataError("Binance returned no OHLCV candles.")
    if any(len(candle) != len(OHLCV_COLUMNS) for candle in candles):
        raise MarketDataError("Binance returned candles in an unexpected format.")

    frame = pd.DataFrame(candles, columns=OHLCV_COLUMNS).iloc[:-1].copy()
    if frame.empty:
        raise MarketDataError("Not enough candles were returned after removing the forming candle.")

    frame["datetime"] = pd.to_datetime(
        frame["timestamp"], unit="ms", utc=True, errors="coerce"
    )
    for column in PRICE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["datetime", *PRICE_COLUMNS])
    if frame.empty:
        raise MarketDataError("No valid closed OHLCV candles were returned.")

    frame = frame.set_index("datetime", drop=False).sort_index()
    _add_indicators(frame)
    return frame


def get_market_snapshot(
    symbol: str | None = None,
    timeframe: str | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    """Return the latest closed candle, indicators, levels, and recent candles."""
    symbol = symbol or DEFAULT_SYMBOL
    timeframe = timeframe or DEFAULT_TIMEFRAME
    frame = fetch_market_data(symbol=symbol, timeframe=timeframe, limit=limit)
    latest = frame.iloc[-1]

    indicators = {}
    for name in INDICATOR_COLUMNS:
        values = frame[name].dropna()
        if not values.empty and math.isfinite(float(values.iloc[-1])):
            digits = 2 if name == "RSI_14" else 6
            indicators[name] = round(float(values.iloc[-1]), digits)

    recent_candles = []
    for timestamp, candle in frame.tail(5).iterrows():
        recent_candles.append(
            {
                "timestamp": _format_timestamp(timestamp),
                "open": round(float(candle["open"]), 8),
                "high": round(float(candle["high"]), 8),
                "low": round(float(candle["low"]), 8),
                "close": round(float(candle["close"]), 8),
                "volume": round(float(candle["volume"]), 8),
            }
        )

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "last_closed_timestamp": _format_timestamp(frame.index[-1]),
        "last_close_price": round(float(latest["close"]), 8),
        "indicators": indicators,
        "support_resistance": {
            "support": round(float(latest["support"]), 8),
            "resistance": round(float(latest["resistance"]), 8),
        },
        "recent_candles": recent_candles,
    }


def _add_indicators(frame: pd.DataFrame) -> None:
    """Add trend, momentum, volatility, and 30-candle level columns in place."""
    close = frame["close"]
    frame["EMA_20"] = EMAIndicator(close=close, window=20).ema_indicator()
    frame["EMA_50"] = EMAIndicator(close=close, window=50).ema_indicator()
    frame["RSI_14"] = RSIIndicator(close=close, window=14).rsi()

    macd = MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    frame["MACD"] = macd.macd()
    frame["MACD_signal"] = macd.macd_signal()
    frame["MACD_hist"] = macd.macd_diff()
    frame["ATR_14"] = AverageTrueRange(
        high=frame["high"], low=frame["low"], close=close, window=14
    ).average_true_range()

    frame["support"] = frame["low"].rolling(window=30, min_periods=1).min()
    frame["resistance"] = frame["high"].rolling(window=30, min_periods=1).max()


def _format_timestamp(timestamp: pd.Timestamp) -> str:
    """Format timestamps as ISO-8601 UTC strings with a compact Z suffix."""
    return timestamp.isoformat().replace("+00:00", "Z")
