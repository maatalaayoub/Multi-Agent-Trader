"""LLM-backed technical analysis with strict validation and safe fallbacks."""

import json
import math
import re
from typing import Any

import requests

from config import (
    DEFAULT_SYMBOL,
    DEFAULT_TIMEFRAME,
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MODEL,
)
from data.market_data import MarketDataError, get_market_snapshot

REQUEST_TIMEOUT_SECONDS = 30
MAX_OBSERVATIONS = 5
ERROR_SNIPPET_LIMIT = 180
SNAPSHOT_FIELDS = (
    "symbol",
    "timeframe",
    "last_closed_timestamp",
    "last_close_price",
    "indicators",
    "support_resistance",
    "recent_candles",
)

SYSTEM_PROMPT = """You are a technical analyst for a demo-trading project.
Analyze ONLY the supplied closed-candle market snapshot and its local indicators.
Do not use external facts, news, assumptions, or unsupplied data. Do not invent
values. Do not place, propose, or execute real orders; any signal and levels are
educational analysis only. Return exactly one JSON object with these fields:
symbol (string), timeframe (string), trend ("bullish"|"bearish"|"sideways"),
signal ("BUY"|"SELL"|"HOLD"), confidence (integer 0-100),
key_observations (1-5 short strings grounded in supplied values),
risk_levels (object with suggested_entry, stop_loss, take_profit; each a
positive number or null), and rationale (concise string). For HOLD, all three
risk_levels must be null. For BUY, entry should be near last_close_price,
stop_loss below entry, and take_profit above entry. For SELL, reverse those
relationships. Use ATR_14 to keep non-HOLD levels proportionate. Output JSON
only, with no Markdown fences or additional properties."""


class TechnicalAnalystError(ValueError):
    """Raised when an LLM response does not match the analyst contract."""


def analyze_market(snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
    """Analyze a market snapshot, or fetch one, returning a validated result.

    API, parsing, and validation failures return a conservative HOLD result.
    """
    if snapshot is None:
        try:
            snapshot = get_market_snapshot()
        except (MarketDataError, ValueError):
            return _fallback_result(None, "Market data was unavailable.")

    if not isinstance(snapshot, dict):
        return _fallback_result(None, "The market snapshot was invalid.")

    if not LLM_API_KEY:
        return _fallback_result(
            snapshot, "LLM_API_KEY is not configured; no model analysis was run."
        )

    try:
        prompt_snapshot = _select_snapshot_fields(snapshot)
        result = _request_analysis(prompt_snapshot)
        return _validate_analysis(result, prompt_snapshot)
    except requests.RequestException as error:
        return _fallback_result(
            snapshot, f"LLM request failed ({type(error).__name__})."
        )
    except TechnicalAnalystError as error:
        reason = _safe_snippet(str(error)) or "LLM response was invalid."
        return _fallback_result(snapshot, reason)
    except (TypeError, ValueError):
        return _fallback_result(snapshot, "The market snapshot was invalid.")


def _select_snapshot_fields(snapshot: dict[str, Any]) -> dict[str, Any]:
    """Whitelist public market fields before including data in an LLM request."""
    selected = {name: snapshot[name] for name in SNAPSHOT_FIELDS if name in snapshot}
    for required in ("symbol", "timeframe", "last_close_price", "indicators"):
        if required not in selected:
            raise TechnicalAnalystError(f"Market snapshot is missing {required}.")
    if not isinstance(selected["symbol"], str) or not selected["symbol"].strip():
        raise TechnicalAnalystError("Market snapshot symbol must be a non-empty string.")
    if not isinstance(selected["timeframe"], str) or not selected["timeframe"].strip():
        raise TechnicalAnalystError("Market snapshot timeframe must be a non-empty string.")
    if _positive_number(selected["last_close_price"]) is None:
        raise TechnicalAnalystError("Market snapshot close must be a positive number.")
    if not isinstance(selected["indicators"], dict):
        raise TechnicalAnalystError("Market snapshot indicators must be an object.")
    try:
        json.dumps(selected, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise TechnicalAnalystError("Market snapshot is not JSON serializable.") from error
    return selected


def _request_analysis(snapshot: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "model": LLM_MODEL,
        "temperature": 0,
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(snapshot, allow_nan=False),
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    response = requests.post(
        f"{LLM_BASE_URL}/chat/completions",
        headers=headers,
        json=payload,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    if response.status_code == 400:
        retry_payload = payload.copy()
        retry_payload.pop("response_format", None)
        response = requests.post(
            f"{LLM_BASE_URL}/chat/completions",
            headers=headers,
            json=retry_payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    if response.status_code >= 400:
        snippet = _safe_snippet(response.text)
        detail = f": {snippet}" if snippet else ""
        raise TechnicalAnalystError(
            f"LLM HTTP {response.status_code}{detail}"
        )

    try:
        choice = response.json()["choices"][0]
        message = choice["message"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise TechnicalAnalystError(
            f"LLM response envelope was invalid ({type(error).__name__})."
        ) from None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
        if isinstance(finish_reason, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,40}", finish_reason):
            raise TechnicalAnalystError(
                f"LLM returned no message content (finish_reason={finish_reason})."
            )
        raise TechnicalAnalystError("LLM returned no message content.")
    return _extract_json_object(content)


def _extract_json_object(content: Any) -> dict[str, Any]:
    if not isinstance(content, str):
        raise TechnicalAnalystError("LLM message content was not text.")

    cleaned = re.sub(
        r"<think\b[^>]*>.*?</think\s*>", "", content, flags=re.IGNORECASE | re.DOTALL
    )
    cleaned = re.sub(
        r"```(?:json)?\s*(.*?)```",
        lambda match: match.group(1),
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()

    decoder = json.JSONDecoder()
    for offset, character in enumerate(cleaned):
        if character != "{":
            continue
        try:
            result, _ = decoder.raw_decode(cleaned[offset:])
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict):
            return result

    snippet = _safe_snippet(cleaned)
    detail = f": {snippet}" if snippet else ""
    raise TechnicalAnalystError(f"LLM content contained no valid JSON object{detail}.")


def _safe_snippet(value: Any) -> str:
    """Return a short error detail with credentials and control characters removed."""
    if not isinstance(value, str):
        return ""
    snippet = value.replace(LLM_API_KEY, "[REDACTED]") if LLM_API_KEY else value
    snippet = re.sub(
        r'(?i)"(?:reasoning|analysis|thoughts?)"\s*:\s*"(?:\\.|[^"\\])*"',
        '"reasoning":"[REDACTED]"',
        snippet,
    )
    snippet = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;\"']+",
        r"\1[REDACTED]",
        snippet,
    )
    snippet = re.sub(r"[\r\n\t]+", " ", snippet)
    return snippet.strip()[:ERROR_SNIPPET_LIMIT]


def _validate_analysis(
    result: dict[str, Any], snapshot: dict[str, Any]
) -> dict[str, Any]:
    symbol = snapshot["symbol"]
    timeframe = snapshot["timeframe"]
    if result.get("symbol") != symbol or result.get("timeframe") != timeframe:
        raise TechnicalAnalystError("LLM response does not match the snapshot.")

    trend = result.get("trend")
    signal = result.get("signal")
    if trend not in {"bullish", "bearish", "sideways"}:
        raise TechnicalAnalystError("LLM response has an invalid trend.")
    if signal not in {"BUY", "SELL", "HOLD"}:
        raise TechnicalAnalystError("LLM response has an invalid signal.")

    confidence = result.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, int):
        raise TechnicalAnalystError("Confidence must be an integer.")
    if not 0 <= confidence <= 100:
        raise TechnicalAnalystError("Confidence must be between 0 and 100.")

    observations = result.get("key_observations")
    if not isinstance(observations, list) or not 1 <= len(observations) <= MAX_OBSERVATIONS:
        raise TechnicalAnalystError("LLM response has an invalid observation list.")
    if any(
        not isinstance(item, str) or not item.strip() or len(item.strip()) > 240
        for item in observations
    ):
        raise TechnicalAnalystError("LLM response has an invalid observation.")

    rationale = result.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip() or len(rationale) > 500:
        raise TechnicalAnalystError("LLM response has an invalid rationale.")

    risk_levels = result.get("risk_levels")
    required_levels = ("suggested_entry", "stop_loss", "take_profit")
    if not isinstance(risk_levels, dict) or any(
        name not in risk_levels for name in required_levels
    ):
        raise TechnicalAnalystError("LLM response has invalid risk levels.")
    levels = {name: risk_levels[name] for name in required_levels}

    if signal == "HOLD":
        if any(value is not None for value in levels.values()):
            raise TechnicalAnalystError("HOLD responses must use null risk levels.")
    else:
        _validate_trade_levels(levels, signal, snapshot)

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "trend": trend,
        "signal": signal,
        "confidence": confidence,
        "key_observations": [item.strip() for item in observations],
        "risk_levels": levels,
        "rationale": rationale.strip(),
    }


def _validate_trade_levels(
    levels: dict[str, Any], signal: str, snapshot: dict[str, Any]
) -> None:
    numeric_levels = {}
    for name, value in levels.items():
        numeric_value = _positive_number(value)
        if numeric_value is None:
            raise TechnicalAnalystError("Trade levels must be positive finite numbers.")
        numeric_levels[name] = numeric_value

    indicators = snapshot.get("indicators", {})
    close = _positive_number(snapshot.get("last_close_price"))
    atr = _positive_number(indicators.get("ATR_14"))
    if close is None or atr is None:
        raise TechnicalAnalystError("A valid close and ATR are required for trade levels.")

    entry = numeric_levels["suggested_entry"]
    stop = numeric_levels["stop_loss"]
    target = numeric_levels["take_profit"]
    max_entry_offset = max(2 * atr, close * 0.02)
    max_level_offset = max(5 * atr, close * 0.05)
    if abs(entry - close) > max_entry_offset:
        raise TechnicalAnalystError("Suggested entry is too far from the last close.")
    if any(abs(value - close) > max_level_offset for value in (stop, target)):
        raise TechnicalAnalystError("Stop or target is too far from the last close.")

    if signal == "BUY" and not stop < entry < target:
        raise TechnicalAnalystError("BUY levels must satisfy stop < entry < target.")
    if signal == "SELL" and not target < entry < stop:
        raise TechnicalAnalystError("SELL levels must satisfy target < entry < stop.")


def _fallback_result(
    snapshot: dict[str, Any] | None, reason: str
) -> dict[str, Any]:
    """Return a structured HOLD without inventing directional market claims."""
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    symbol = snapshot.get("symbol")
    timeframe = snapshot.get("timeframe")
    if not isinstance(symbol, str) or not symbol.strip():
        symbol = DEFAULT_SYMBOL
    if not isinstance(timeframe, str) or not timeframe.strip():
        timeframe = DEFAULT_TIMEFRAME
    observations = []

    close = _positive_number(snapshot.get("last_close_price"))
    if close is not None:
        observations.append(f"Last closed price: {close:g}.")
    indicators = snapshot.get("indicators")
    if isinstance(indicators, dict):
        for name in ("EMA_20", "EMA_50", "RSI_14", "MACD", "ATR_14"):
            value = _finite_number(indicators.get(name))
            if value is not None:
                observations.append(f"{name}: {value:g}.")
            if len(observations) >= MAX_OBSERVATIONS:
                break
    if not observations:
        observations.append("No usable closed-candle values were available.")

    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "trend": "sideways",
        "signal": "HOLD",
        "confidence": 0,
        "key_observations": observations,
        "risk_levels": {
            "suggested_entry": None,
            "stop_loss": None,
            "take_profit": None,
        },
        "rationale": f"{reason} No directional conclusion was produced.",
    }


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric_value = float(value)
    except (OverflowError, ValueError):
        return None
    return numeric_value if math.isfinite(numeric_value) else None


def _positive_number(value: Any) -> float | None:
    numeric_value = _finite_number(value)
    return numeric_value if numeric_value is not None and numeric_value > 0 else None
