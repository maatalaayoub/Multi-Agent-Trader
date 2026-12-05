"""Helpers to isolate the unit-test process from local credentials and settings."""

import os


_LOCAL_SETTINGS = (
    "EXCHANGE_API_KEY",
    "EXCHANGE_SECRET_KEY",
    "DASHBOARD_API_TOKEN",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "RISK_PER_TRADE_PCT",
    "MIN_CONFIDENCE",
    "MIN_RISK_REWARD",
    "MAX_ATR_PCT",
    "ALLOW_TESTNET_EXECUTION",
    "AUTOPILOT_ENABLED",
    "LOOP_INTERVAL_SECONDS",
    "MIN_PRICE_CHANGE_PCT_FOR_LLM",
    "MAX_LLM_CALLS_PER_HOUR",
    "REPORT_LOG_PATH",
    "REPORT_INTERVAL_MINUTES",
)


def isolate_test_environment() -> None:
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    for name in _LOCAL_SETTINGS:
        os.environ.pop(name, None)
