"""Deterministic demo-trading risk checks and position sizing."""

import math
from collections.abc import Mapping
from typing import Any

import ccxt

from config import (
    DEFAULT_SYMBOL,
    DEFAULT_TIMEFRAME,
    EXCHANGE_API_KEY,
    EXCHANGE_SECRET_KEY,
    MAX_ATR_PCT,
    MAX_RISK_PER_TRADE_PCT,
    MIN_CONFIDENCE,
    MIN_RISK_REWARD,
    RISK_PER_TRADE_PCT,
    USE_TESTNET,
)
from data.market_data import MarketDataError, get_market_snapshot


class RiskInputError(ValueError):
    """Raised internally when analysis levels are incomplete or invalid."""


def evaluate_risk(
    technical_analysis: Mapping[str, Any],
    market_snapshot: Mapping[str, Any] | None = None,
    account_balance: Any = None,
) -> dict[str, Any]:
    """Evaluate an analyst result without placing orders.

    ``account_balance`` may be a numeric available quote balance or a CCXT
    balance mapping. When omitted, the free quote balance is read from Binance
    Spot Testnet only.
    """
    analysis = technical_analysis if isinstance(technical_analysis, Mapping) else {}
    source_signal = analysis.get("signal")
    if not isinstance(source_signal, str):
        source_signal = "UNKNOWN"
    source_confidence = _confidence(analysis.get("confidence"))

    snapshot = market_snapshot
    if snapshot is None:
        try:
            snapshot = get_market_snapshot(
                symbol=_text(analysis.get("symbol"), DEFAULT_SYMBOL),
                timeframe=_text(analysis.get("timeframe"), DEFAULT_TIMEFRAME),
            )
        except (MarketDataError, ValueError):
            return _result(
                analysis,
                None,
                source_signal,
                source_confidence,
                "HOLD",
                ["Market snapshot was unavailable; sizing was not evaluated."],
            )
    if not isinstance(snapshot, Mapping):
        return _result(
            analysis,
            None,
            source_signal,
            source_confidence,
            "HOLD",
            ["Market snapshot was invalid; sizing was not evaluated."],
        )

    symbol = _text(analysis.get("symbol"), _text(snapshot.get("symbol"), DEFAULT_SYMBOL))
    timeframe = _text(
        analysis.get("timeframe"), _text(snapshot.get("timeframe"), DEFAULT_TIMEFRAME)
    )
    snapshot_symbol = _text(snapshot.get("symbol"), symbol)
    snapshot_timeframe = _text(snapshot.get("timeframe"), timeframe)
    if symbol != snapshot_symbol or timeframe != snapshot_timeframe:
        return _result(
            analysis,
            snapshot,
            source_signal,
            source_confidence,
            "REJECTED",
            ["Technical analysis does not match the supplied market snapshot."],
        )
    if source_signal == "HOLD":
        return _result(
            analysis,
            snapshot,
            source_signal,
            source_confidence,
            "HOLD",
            ["Technical analyst signal is HOLD; no position was sized."],
        )
    if source_signal not in {"BUY", "SELL"}:
        return _result(
            analysis,
            snapshot,
            source_signal,
            source_confidence,
            "REJECTED",
            ["Signal must be BUY, SELL, or HOLD."],
        )

    reasons = []
    notes = []
    if source_confidence is None:
        reasons.append("Confidence must be an integer from 0 to 100.")
    elif source_confidence < MIN_CONFIDENCE:
        reasons.append(f"Confidence is below the {MIN_CONFIDENCE} minimum.")

    close = _positive_number(snapshot.get("last_close_price"))
    indicators = snapshot.get("indicators")
    atr = _positive_number(indicators.get("ATR_14")) if isinstance(indicators, Mapping) else None
    if close is None:
        reasons.append("Snapshot last_close_price must be a positive finite number.")
    if atr is None:
        reasons.append("Snapshot ATR_14 must be a positive finite number.")
    if reasons and (close is None or atr is None):
        return _result(
            analysis, snapshot, source_signal, source_confidence, "REJECTED", reasons
        )

    atr_pct = atr / close * 100
    if atr_pct > MAX_ATR_PCT:
        reasons.append(
            f"ATR volatility {atr_pct:.2f}% exceeds the {MAX_ATR_PCT:g}% maximum."
        )

    try:
        entry, stop, target, derived_levels = _resolve_levels(
            source_signal, analysis.get("risk_levels"), atr
        )
    except RiskInputError as error:
        reasons.append(str(error))
        return _result(
            analysis,
            snapshot,
            source_signal,
            source_confidence,
            "REJECTED",
            notes + reasons,
        )
    if derived_levels:
        notes.append("Missing stop/target levels were derived from ATR.")

    max_entry_offset = max(2 * atr, close * 0.02)
    if abs(entry - close) > max_entry_offset:
        reasons.append("Suggested entry is too far from the last closed price.")

    risk_per_unit = abs(entry - stop)
    reward_per_unit = abs(target - entry)
    if not math.isfinite(risk_per_unit) or risk_per_unit <= 0:
        reasons.append("Stop-loss distance must be a positive finite number.")
        return _result(
            analysis, snapshot, source_signal, source_confidence, "REJECTED", reasons
        )
    if not math.isfinite(reward_per_unit):
        reasons.append("Take-profit distance must be finite.")
        return _result(
            analysis, snapshot, source_signal, source_confidence, "REJECTED", reasons
        )
    risk_reward = reward_per_unit / risk_per_unit
    if not math.isfinite(risk_reward):
        reasons.append("Risk/reward ratio must be finite.")
        return _result(
            analysis, snapshot, source_signal, source_confidence, "REJECTED", reasons
        )
    if risk_reward + 1e-12 < MIN_RISK_REWARD:
        reasons.append(
            f"Risk/reward {risk_reward:.2f} is below the {MIN_RISK_REWARD:g} minimum."
        )
    if reasons:
        return _result(
            analysis,
            snapshot,
            source_signal,
            source_confidence,
            "REJECTED",
            notes + reasons,
            entry=entry,
            stop=stop,
            target=target,
            risk_reward=risk_reward,
        )

    try:
        quote_currency = _quote_currency(symbol)
    except ValueError:
        return _result(
            analysis,
            snapshot,
            source_signal,
            source_confidence,
            "REJECTED",
            ["Market symbol must include a quote currency."],
            entry=entry,
            stop=stop,
            target=target,
            risk_reward=risk_reward,
        )
    if account_balance is None:
        available_balance, balance_error = _fetch_quote_balance(quote_currency)
    else:
        available_balance = _extract_quote_balance(account_balance, quote_currency)
        balance_error = None
        if available_balance is None:
            balance_error = f"Provided {quote_currency} balance was invalid."
    if available_balance is None:
        return _result(
            analysis,
            snapshot,
            source_signal,
            source_confidence,
            "HOLD",
            notes + [balance_error or "Available quote balance could not be determined."],
            entry=entry,
            stop=stop,
            target=target,
            risk_reward=risk_reward,
        )
    if available_balance <= 0:
        return _result(
            analysis,
            snapshot,
            source_signal,
            source_confidence,
            "REJECTED",
            notes + [f"Available {quote_currency} balance must be greater than zero."],
            entry=entry,
            stop=stop,
            target=target,
            risk_reward=risk_reward,
        )

    effective_risk_pct = min(RISK_PER_TRADE_PCT, MAX_RISK_PER_TRADE_PCT)
    if RISK_PER_TRADE_PCT > MAX_RISK_PER_TRADE_PCT:
        notes.append(
            f"Configured risk per trade was capped at the {MAX_RISK_PER_TRADE_PCT:g}% hard maximum."
        )
    max_risk_amount = available_balance * effective_risk_pct / 100
    if not math.isfinite(max_risk_amount) or max_risk_amount <= 0:
        return _result(
            analysis,
            snapshot,
            source_signal,
            source_confidence,
            "REJECTED",
            ["Calculated risk amount is not a positive finite number."],
            entry=entry,
            stop=stop,
            target=target,
            risk_reward=risk_reward,
        )
    base_size = max_risk_amount / risk_per_unit
    quote_size = base_size * entry
    reasons = notes + [
        f"Signal, confidence, volatility, levels, and risk/reward checks passed."
    ]
    if not math.isfinite(quote_size) or quote_size > available_balance:
        quote_size = available_balance
        base_size = quote_size / entry
        risk_amount = base_size * risk_per_unit
        reasons.append("Position size was capped to the available quote balance.")
    else:
        risk_amount = max_risk_amount

    return _result(
        analysis,
        snapshot,
        source_signal,
        source_confidence,
        "APPROVED",
        reasons,
        entry=entry,
        stop=stop,
        target=target,
        risk_amount=risk_amount,
        position_quote=quote_size,
        position_base=base_size,
        risk_reward=risk_reward,
    )


def _resolve_levels(
    signal: str, raw_levels: Any, atr: float
) -> tuple[float, float, float, bool]:
    if not isinstance(raw_levels, Mapping):
        raise RiskInputError("Risk levels must be provided as an object.")

    raw_entry = raw_levels.get("suggested_entry")
    entry = _positive_number(raw_entry)
    if entry is None:
        raise RiskInputError("A positive suggested_entry is required.")

    raw_stop = raw_levels.get("stop_loss")
    raw_target = raw_levels.get("take_profit")
    stop = _positive_number(raw_stop) if raw_stop is not None else None
    target = _positive_number(raw_target) if raw_target is not None else None
    if raw_stop is not None and stop is None:
        raise RiskInputError("stop_loss must be a positive finite number.")
    if raw_target is not None and target is None:
        raise RiskInputError("take_profit must be a positive finite number.")

    derived = False
    if stop is None:
        stop = entry - atr if signal == "BUY" else entry + atr
        derived = True
    if target is None:
        risk_distance = abs(entry - stop)
        reward_distance = max(risk_distance, atr) * MIN_RISK_REWARD
        target = entry + reward_distance if signal == "BUY" else entry - reward_distance
        derived = True

    if (
        not math.isfinite(stop)
        or not math.isfinite(target)
        or stop <= 0
        or target <= 0
    ):
        raise RiskInputError("Derived stop_loss and take_profit must be positive.")
    if signal == "BUY" and not stop < entry < target:
        raise RiskInputError("BUY levels must satisfy stop_loss < entry < take_profit.")
    if signal == "SELL" and not target < entry < stop:
        raise RiskInputError("SELL levels must satisfy take_profit < entry < stop_loss.")
    return entry, stop, target, derived


def _fetch_quote_balance(quote_currency: str) -> tuple[float | None, str | None]:
    if not USE_TESTNET:
        return None, "Balance lookup is restricted to Binance Testnet."
    if not EXCHANGE_API_KEY or not EXCHANGE_SECRET_KEY:
        return None, "Binance Testnet API credentials are not configured."
    try:
        exchange = ccxt.binance(
            {
                "apiKey": EXCHANGE_API_KEY,
                "secret": EXCHANGE_SECRET_KEY,
                "enableRateLimit": True,
            }
        )
        exchange.set_sandbox_mode(True)
        balance = exchange.fetch_balance()
    except ccxt.BaseError as error:
        return None, f"Binance Testnet balance lookup failed ({type(error).__name__})."
    available = _extract_quote_balance(balance, quote_currency)
    if available is None:
        return None, f"Available {quote_currency} balance was not returned."
    return available, None


def _extract_quote_balance(balance: Any, quote_currency: str) -> float | None:
    if isinstance(balance, Mapping):
        if isinstance(balance.get("free"), Mapping):
            amount = balance["free"].get(quote_currency)
        elif quote_currency in balance:
            quote_balance = balance[quote_currency]
            if isinstance(quote_balance, Mapping):
                amount = quote_balance.get(
                    "free", quote_balance.get("available", quote_balance.get("total"))
                )
            else:
                amount = quote_balance
        else:
            amount = None
    else:
        amount = balance

    numeric_amount = _finite_number(amount)
    return numeric_amount if numeric_amount is not None and numeric_amount >= 0 else None


def _quote_currency(symbol: str) -> str:
    parts = symbol.split("/")
    if len(parts) != 2 or not parts[1].split(":")[0]:
        raise ValueError("Market symbol must include a quote currency.")
    return parts[1].split(":")[0]


def _result(
    analysis: Mapping[str, Any],
    snapshot: Mapping[str, Any] | None,
    source_signal: str,
    source_confidence: int | None,
    decision: str,
    reasons: list[str],
    *,
    entry: float | None = None,
    stop: float | None = None,
    target: float | None = None,
    risk_amount: float = 0.0,
    position_quote: float = 0.0,
    position_base: float = 0.0,
    risk_reward: float | None = None,
) -> dict[str, Any]:
    snapshot = snapshot if isinstance(snapshot, Mapping) else {}
    symbol = _text(analysis.get("symbol"), _text(snapshot.get("symbol"), DEFAULT_SYMBOL))
    timeframe = _text(
        analysis.get("timeframe"), _text(snapshot.get("timeframe"), DEFAULT_TIMEFRAME)
    )
    return {
        "symbol": symbol,
        "timeframe": timeframe,
        "source_signal": source_signal,
        "source_confidence": source_confidence,
        "decision": decision,
        "approved": decision == "APPROVED",
        "risk_amount_quote": round(risk_amount, 8),
        "position_size_quote": round(position_quote, 8),
        "position_size_base": round(position_base, 12),
        "risk_reward_ratio": round(risk_reward, 4) if risk_reward is not None else None,
        "entry_price": round(entry, 8) if entry is not None else None,
        "stop_loss": round(stop, 8) if stop is not None else None,
        "take_profit": round(target, 8) if target is not None else None,
        "reasons": reasons,
    }


def _confidence(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 100:
        return None
    return value


def _text(value: Any, fallback: str) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else fallback


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _positive_number(value: Any) -> float | None:
    number = _finite_number(value)
    return number if number is not None and number > 0 else None
