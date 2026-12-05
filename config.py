"""Starter settings for the demo trading project."""

import math
import os

from dotenv import load_dotenv

load_dotenv(override=False)

# Market data and strategy defaults. No live trading is implemented.
DEFAULT_SYMBOL = "BTC/USDT"
DEFAULT_TIMEFRAME = "1h"

# The connection test always uses Binance Spot Testnet.
USE_TESTNET = True
EXCHANGE_API_KEY = os.getenv("EXCHANGE_API_KEY", "").strip()
EXCHANGE_SECRET_KEY = os.getenv("EXCHANGE_SECRET_KEY", "").strip()
DASHBOARD_API_TOKEN = os.getenv("DASHBOARD_API_TOKEN", "").strip()

# OpenAI-compatible chat-completions settings. Keep the API key in .env.
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_BASE_URL = (
    os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    or "https://api.openai.com/v1"
)
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"


def _read_float_setting(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return float(value)
    except ValueError:
        raise ValueError(f"{name} must be a number.") from None


def _read_int_setting(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{name} must be an integer.") from None


def _read_bool_setting(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false.")


RISK_PER_TRADE_PCT = _read_float_setting("RISK_PER_TRADE_PCT", 1.0)
RISK_PER_TRADE_PERCENT = RISK_PER_TRADE_PCT
MAX_RISK_PER_TRADE_PCT = 1.0
MAX_QUOTE_EXPOSURE_USDT = 50.0
MIN_CONFIDENCE = _read_int_setting("MIN_CONFIDENCE", 60)
MIN_RISK_REWARD = _read_float_setting("MIN_RISK_REWARD", 1.5)
MAX_ATR_PCT = _read_float_setting("MAX_ATR_PCT", 8.0)
ALLOW_TESTNET_EXECUTION = _read_bool_setting("ALLOW_TESTNET_EXECUTION", False)
AUTOPILOT_ENABLED = _read_bool_setting("AUTOPILOT_ENABLED", False)
LOOP_INTERVAL_SECONDS = _read_int_setting("LOOP_INTERVAL_SECONDS", 300)
MIN_PRICE_CHANGE_PCT_FOR_LLM = _read_float_setting(
    "MIN_PRICE_CHANGE_PCT_FOR_LLM", 0.35
)
MAX_LLM_CALLS_PER_HOUR = _read_int_setting("MAX_LLM_CALLS_PER_HOUR", 20)
REPORT_LOG_PATH = (
    os.getenv("REPORT_LOG_PATH", "logs/autopilot_events.jsonl").strip()
    or "logs/autopilot_events.jsonl"
)
REPORT_INTERVAL_MINUTES = _read_int_setting("REPORT_INTERVAL_MINUTES", 240)

if not math.isfinite(RISK_PER_TRADE_PCT) or not 0 < RISK_PER_TRADE_PCT <= 100:
    raise ValueError("RISK_PER_TRADE_PCT must be greater than 0 and at most 100.")
if not 0 <= MIN_CONFIDENCE <= 100:
    raise ValueError("MIN_CONFIDENCE must be between 0 and 100.")
if not math.isfinite(MIN_RISK_REWARD) or MIN_RISK_REWARD <= 0:
    raise ValueError("MIN_RISK_REWARD must be greater than 0.")
if not math.isfinite(MAX_ATR_PCT) or MAX_ATR_PCT <= 0:
    raise ValueError("MAX_ATR_PCT must be greater than 0.")
if LOOP_INTERVAL_SECONDS <= 0:
    raise ValueError("LOOP_INTERVAL_SECONDS must be greater than 0.")
if (
    not math.isfinite(MIN_PRICE_CHANGE_PCT_FOR_LLM)
    or MIN_PRICE_CHANGE_PCT_FOR_LLM < 0
):
    raise ValueError("MIN_PRICE_CHANGE_PCT_FOR_LLM must not be negative.")
if MAX_LLM_CALLS_PER_HOUR <= 0:
    raise ValueError("MAX_LLM_CALLS_PER_HOUR must be greater than 0.")
if REPORT_INTERVAL_MINUTES <= 0:
    raise ValueError("REPORT_INTERVAL_MINUTES must be greater than 0.")
