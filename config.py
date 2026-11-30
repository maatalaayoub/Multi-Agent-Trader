"""Starter settings for the demo trading project."""

import os

from dotenv import load_dotenv

load_dotenv(override=False)

# Market data and strategy defaults. No live trading is implemented.
DEFAULT_SYMBOL = "BTC/USDT"
DEFAULT_TIMEFRAME = "1h"
RISK_PER_TRADE_PERCENT = 1.0

# The connection test always uses Binance Spot Testnet.
USE_TESTNET = True

# OpenAI-compatible chat-completions settings. Keep the API key in .env.
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_BASE_URL = (
    os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    or "https://api.openai.com/v1"
)
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
