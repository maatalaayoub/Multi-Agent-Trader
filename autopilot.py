"""Continuous, testnet-only analysis and reporting worker."""

import argparse
import json
import math
import sys
import time
import threading
import uuid
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import ccxt

from agents.execution_agent import execute_demo_order
from agents.risk_manager import evaluate_risk
from agents.technical_analyst import analyze_market
from config import (
    ALLOW_TESTNET_EXECUTION,
    AUTOPILOT_ENABLED,
    DEFAULT_SYMBOL,
    DEFAULT_TIMEFRAME,
    EXCHANGE_API_KEY,
    EXCHANGE_SECRET_KEY,
    LLM_API_KEY,
    LOOP_INTERVAL_SECONDS,
    MAX_LLM_CALLS_PER_HOUR,
    MIN_PRICE_CHANGE_PCT_FOR_LLM,
    REPORT_INTERVAL_MINUTES,
    REPORT_LOG_PATH,
    USE_TESTNET,
)
from data.market_data import get_market_snapshot


PROJECT_ROOT = Path(__file__).resolve().parent


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


EVENT_LOG_PATH = _resolve_path(REPORT_LOG_PATH)
REPORT_JSON_PATH = EVENT_LOG_PATH.parent / "latest_report.json"
REPORT_MARKDOWN_PATH = EVENT_LOG_PATH.parent / "latest_report.md"
EVENT_LOCK = threading.Lock()


class EventLogError(RuntimeError):
    """Raised when persisted events cannot be safely read or written."""


def append_event(event: Mapping[str, Any]) -> None:
    entry = dict(event)
    entry.setdefault("timestamp", _utc_now().isoformat().replace("+00:00", "Z"))
    try:
        serialized = json.dumps(entry, separators=(",", ":"), allow_nan=False)
        with EVENT_LOCK:
            EVENT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with EVENT_LOG_PATH.open("a", encoding="utf-8") as output:
                output.write(serialized + "\n")
                output.flush()
    except (OSError, TypeError, ValueError) as error:
        raise EventLogError(
            f"Could not persist autopilot event ({type(error).__name__})."
        ) from None


def read_recent_events(limit: int = 30) -> list[dict[str, Any]]:
    if limit <= 0:
        return []
    return _read_events()[-limit:][::-1]


def read_latest_report() -> dict[str, Any] | None:
    try:
        with REPORT_JSON_PATH.open("r", encoding="utf-8") as report_file:
            data = json.load(report_file)
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as error:
        raise EventLogError(
            f"Could not read the latest report ({type(error).__name__})."
        ) from None
    if not isinstance(data, dict):
        raise EventLogError("Latest autopilot report has an invalid JSON shape.")
    return data


def get_autopilot_status() -> dict[str, Any]:
    recent = read_recent_events(limit=1)
    last_event = recent[0] if recent else None
    last_timestamp = _parse_timestamp(
        last_event.get("timestamp") if isinstance(last_event, Mapping) else None
    )
    age_seconds = (
        max(0, int((_utc_now() - last_timestamp).total_seconds()))
        if last_timestamp is not None
        else None
    )
    recent_enough = age_seconds is not None and age_seconds <= max(
        LOOP_INTERVAL_SECONDS * 2, LOOP_INTERVAL_SECONDS + 60
    )
    if not AUTOPILOT_ENABLED:
        worker_status = "DISABLED"
    elif recent_enough:
        worker_status = "ACTIVE"
    elif last_event is None:
        worker_status = "WAITING"
    else:
        worker_status = "STALE"
    return {
        "enabled": AUTOPILOT_ENABLED,
        "worker_status": worker_status,
        "use_testnet": USE_TESTNET,
        "execution_allowed": AUTOPILOT_ENABLED
        and USE_TESTNET
        and ALLOW_TESTNET_EXECUTION,
        "last_cycle_at": last_event.get("timestamp") if last_event else None,
    }


def build_periodic_report(hours: float = 24) -> dict[str, Any]:
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("hours must be a positive finite number.")

    generated_at = _utc_now()
    period_start = generated_at - timedelta(hours=hours)
    events = [
        event
        for event in _read_events()
        if (timestamp := _parse_timestamp(event.get("timestamp"))) is not None
        and period_start <= timestamp <= generated_at
    ]
    cycles = [
        event
        for event in events
        if event.get("event_type") in {"CYCLE", "TOKEN_SAVED", "CYCLE_ERROR"}
    ]
    llm_calls = sum(event.get("event_type") == "LLM_ATTEMPT" for event in events)
    llm_calls += sum(
        bool(event.get("llm_called")) and not event.get("llm_call_id")
        for event in cycles
    )
    skipped_cycles = sum(not bool(event.get("llm_called")) for event in cycles)
    token_saved_cycles = sum(
        event.get("event_type") == "TOKEN_SAVED" for event in cycles
    )
    executed_buys = sum(
        event.get("execution_status") == "EXECUTED" and event.get("signal") == "BUY"
        for event in cycles
    )
    executed_sells = sum(
        event.get("execution_status") == "EXECUTED" and event.get("signal") == "SELL"
        for event in cycles
    )

    report = {
        "generated_at": generated_at.isoformat().replace("+00:00", "Z"),
        "period_hours": hours,
        "period_start": period_start.isoformat().replace("+00:00", "Z"),
        "total_cycles": len(cycles),
        "llm_calls": llm_calls,
        "llm_skipped_cycles": skipped_cycles,
        "token_saved_cycles": token_saved_cycles,
        "executed_demo_buys": executed_buys,
        "executed_demo_sells": executed_sells,
        "testnet_portfolio": _fetch_testnet_portfolio(),
    }

    try:
        REPORT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_JSON_PATH.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        REPORT_MARKDOWN_PATH.write_text(
            _report_markdown(report),
            encoding="utf-8",
        )
    except (OSError, TypeError, ValueError) as error:
        raise EventLogError(
            f"Could not save periodic report ({type(error).__name__})."
        ) from None
    return report


def run_cycle(force: bool = False) -> dict[str, Any]:
    """Run one market/analysis/risk cycle; convert unexpected failures to events."""
    try:
        return _run_cycle(force=force)
    except Exception as error:
        event = _empty_event(
            token_saved_reason="cycle_error",
            error_type=type(error).__name__,
        )
        _persist_event(event)
        print(
            f"Autopilot cycle failed ({type(error).__name__}); the worker will continue.",
            file=sys.stderr,
            flush=True,
        )
        return event


def _run_cycle(force: bool) -> dict[str, Any]:
    snapshot = get_market_snapshot()
    symbol = str(snapshot.get("symbol", DEFAULT_SYMBOL))
    timeframe = str(snapshot.get("timeframe", DEFAULT_TIMEFRAME))
    events = _read_events()
    now = _utc_now()
    llm_calls = _llm_calls_in_last_hour(events, now)
    previous_call = _last_llm_event(events)
    token_saved_reason = None
    call_reason = None
    llm_call_id = None

    if not LLM_API_KEY:
        token_saved_reason = "llm_api_key_missing"
    elif llm_calls >= MAX_LLM_CALLS_PER_HOUR:
        token_saved_reason = "max_llm_calls_per_hour"
    else:
        should_call, reason = _should_call_llm(snapshot, previous_call, force)
        if should_call:
            call_reason = reason
        else:
            token_saved_reason = reason

    llm_called = token_saved_reason is None
    if llm_called:
        llm_call_id = uuid.uuid4().hex
        append_event(
            {
                "event_type": "LLM_ATTEMPT",
                "timestamp": now.isoformat().replace("+00:00", "Z"),
                "symbol": symbol,
                "timeframe": timeframe,
                "candle_timestamp": snapshot.get("last_closed_timestamp"),
                "llm_called": True,
                "llm_call_id": llm_call_id,
                "token_saved_reason": None,
                "signal": None,
                "risk_decision": None,
                "execution_status": "PENDING",
                "order_id": None,
                "balances_snapshot": None,
                "market_reference": _market_reference(snapshot),
            }
        )
        technical_analysis = analyze_market(snapshot)
    else:
        technical_analysis = _local_hold(snapshot, token_saved_reason)

    risk_decision = evaluate_risk(technical_analysis, market_snapshot=snapshot)
    execution_result = None
    if risk_decision.get("approved") is True and risk_decision.get("decision") == "APPROVED":
        if not AUTOPILOT_ENABLED:
            execution_result = _skipped_execution("AUTOPILOT_ENABLED is false.")
        elif not USE_TESTNET:
            execution_result = _skipped_execution("USE_TESTNET is false.")
        elif not ALLOW_TESTNET_EXECUTION:
            execution_result = _skipped_execution(
                "ALLOW_TESTNET_EXECUTION is false."
            )
        else:
            execution_result = execute_demo_order(
                risk_decision,
                market_snapshot=snapshot,
                dry_run=False,
            )
    else:
        execution_result = _skipped_execution(
            "Risk decision is not approved; no order was submitted."
        )

    balances_snapshot = None
    if execution_result.get("status") == "EXECUTED":
        balances_snapshot = _account_balances_snapshot()

    event = {
        "event_type": "CYCLE" if llm_called else "TOKEN_SAVED",
        "timestamp": now.isoformat().replace("+00:00", "Z"),
        "symbol": symbol,
        "timeframe": timeframe,
        "candle_timestamp": snapshot.get("last_closed_timestamp"),
        "llm_called": llm_called,
        "llm_call_id": llm_call_id,
        "llm_call_reason": call_reason,
        "token_saved_reason": token_saved_reason,
        "signal": technical_analysis.get("signal", "HOLD"),
        "risk_decision": risk_decision,
        "execution_status": execution_result.get("status", "UNKNOWN"),
        "order_id": execution_result.get("order_id"),
        "balances_snapshot": balances_snapshot,
        "market_reference": _market_reference(snapshot),
    }
    _persist_event(event)
    return event


def _should_call_llm(
    snapshot: Mapping[str, Any],
    previous_event: Mapping[str, Any] | None,
    force: bool,
) -> tuple[bool, str]:
    if force:
        return True, "forced"
    if previous_event is None:
        return True, "first_analysis"

    previous_candle = previous_event.get("candle_timestamp")
    current_candle = snapshot.get("last_closed_timestamp")
    previous_candle_time = _parse_timestamp(previous_candle)
    current_candle_time = _parse_timestamp(current_candle)
    if previous_candle_time is not None and current_candle_time is not None:
        if current_candle_time > previous_candle_time:
            return True, "new_closed_candle"
    elif (
        isinstance(previous_candle, str)
        and isinstance(current_candle, str)
        and current_candle != previous_candle
    ):
        return True, "new_closed_candle"

    previous_reference = previous_event.get("market_reference")
    movement_pct = _market_change_pct(
        previous_reference if isinstance(previous_reference, Mapping) else {},
        _market_reference(snapshot),
    )
    if movement_pct >= MIN_PRICE_CHANGE_PCT_FOR_LLM:
        return True, f"market_change_{movement_pct:.3f}_pct"
    return False, "no_new_candle_and_change_below_threshold"


def _market_change_pct(
    previous: Mapping[str, Any], current: Mapping[str, Any]
) -> float:
    old_price = _number(previous.get("last_close_price"))
    new_price = _number(current.get("last_close_price"))
    if old_price is None or new_price is None or old_price <= 0:
        return math.inf

    changes = [abs(new_price - old_price) / old_price * 100]
    old_indicators = previous.get("indicators")
    new_indicators = current.get("indicators")
    if not isinstance(old_indicators, Mapping) or not isinstance(new_indicators, Mapping):
        return max(changes)

    for name in ("EMA_20", "EMA_50", "ATR_14"):
        old_value = _number(old_indicators.get(name))
        new_value = _number(new_indicators.get(name))
        if old_value is not None and new_value is not None and old_value != 0:
            changes.append(abs(new_value - old_value) / abs(old_value) * 100)

    old_macd = _number(old_indicators.get("MACD"))
    new_macd = _number(new_indicators.get("MACD"))
    if old_macd is not None and new_macd is not None:
        changes.append(abs(new_macd - old_macd) / old_price * 100)

    old_rsi = _number(old_indicators.get("RSI_14"))
    new_rsi = _number(new_indicators.get("RSI_14"))
    if old_rsi is not None and new_rsi is not None:
        changes.append(abs(new_rsi - old_rsi))
    return max(changes)


def _llm_calls_in_last_hour(events: list[dict[str, Any]], now: datetime) -> int:
    cutoff = now - timedelta(hours=1)
    count = 0
    seen_call_ids = set()
    for event in events:
        timestamp = _parse_timestamp(event.get("timestamp"))
        if (
            event.get("llm_called") is True
            and timestamp is not None
            and cutoff <= timestamp <= now
        ):
            call_id = event.get("llm_call_id")
            if isinstance(call_id, str):
                if call_id in seen_call_ids:
                    continue
                seen_call_ids.add(call_id)
            count += 1
    return count


def _last_llm_event(events: list[dict[str, Any]]) -> Mapping[str, Any] | None:
    for event in reversed(events):
        if event.get("llm_called") is True:
            return event
    return None


def _local_hold(snapshot: Mapping[str, Any], reason: str) -> dict[str, Any]:
    observations = []
    close = _number(snapshot.get("last_close_price"))
    if close is not None:
        observations.append(f"Last closed price: {close:g}.")
    indicators = snapshot.get("indicators")
    if isinstance(indicators, Mapping):
        for name in ("EMA_20", "EMA_50", "RSI_14", "MACD", "ATR_14"):
            value = _number(indicators.get(name))
            if value is not None:
                observations.append(f"{name}: {value:g}.")
            if len(observations) >= 5:
                break
    if not observations:
        observations.append("No usable closed-candle values were available.")
    return {
        "symbol": snapshot.get("symbol", DEFAULT_SYMBOL),
        "timeframe": snapshot.get("timeframe", DEFAULT_TIMEFRAME),
        "trend": "sideways",
        "signal": "HOLD",
        "confidence": 0,
        "key_observations": observations,
        "risk_levels": {
            "suggested_entry": None,
            "stop_loss": None,
            "take_profit": None,
        },
        "rationale": f"Local token-saving pre-check: {reason}. No LLM call was made.",
    }


def _market_reference(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    indicators = snapshot.get("indicators")
    if not isinstance(indicators, Mapping):
        indicators = {}
    return {
        "last_close_price": _number(snapshot.get("last_close_price")),
        "indicators": {
            name: _number(indicators.get(name))
            for name in ("EMA_20", "EMA_50", "RSI_14", "MACD", "ATR_14")
        },
    }


def _empty_event(
    token_saved_reason: str,
    error_type: str | None = None,
) -> dict[str, Any]:
    event = {
        "event_type": "CYCLE_ERROR",
        "timestamp": _utc_now().isoformat().replace("+00:00", "Z"),
        "symbol": DEFAULT_SYMBOL,
        "timeframe": DEFAULT_TIMEFRAME,
        "candle_timestamp": None,
        "llm_called": False,
        "llm_call_reason": None,
        "token_saved_reason": token_saved_reason,
        "signal": "HOLD",
        "risk_decision": None,
        "execution_status": "SKIPPED",
        "order_id": None,
        "balances_snapshot": None,
        "market_reference": {},
    }
    if error_type:
        event["error_type"] = error_type
    return event


def _skipped_execution(reason: str) -> dict[str, Any]:
    return {"status": "SKIPPED", "order_id": None, "reasons": [reason]}


def _persist_event(event: Mapping[str, Any]) -> None:
    try:
        append_event(event)
    except EventLogError as error:
        print(str(error), file=sys.stderr, flush=True)


def _read_events() -> list[dict[str, Any]]:
    try:
        with EVENT_LOG_PATH.open("r", encoding="utf-8") as event_file:
            lines = event_file.readlines()
    except FileNotFoundError:
        return []
    except OSError as error:
        raise EventLogError(
            f"Could not read autopilot event log ({type(error).__name__})."
        ) from None

    events = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise EventLogError(
                f"Autopilot event log is invalid at line {line_number}."
            ) from error
        if isinstance(event, dict):
            events.append(event)
        else:
            raise EventLogError(
                f"Autopilot event log has a non-object entry at line {line_number}."
            )
    return events


def _fetch_testnet_portfolio() -> dict[str, Any]:
    if not USE_TESTNET:
        return {"available": False, "reason": "Testnet mode is disabled."}
    if not EXCHANGE_API_KEY or not EXCHANGE_SECRET_KEY:
        return {
            "available": False,
            "reason": "Binance Testnet API credentials are not configured.",
        }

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
    except (ccxt.BaseError, OSError, TimeoutError) as error:
        return {
            "available": False,
            "reason": f"Testnet portfolio lookup failed ({type(error).__name__}).",
        }

    if not isinstance(balance, Mapping):
        return {
            "available": False,
            "reason": "Testnet balance response was invalid.",
        }
    free = balance.get("free") or {}
    total = balance.get("total") or {}
    if not isinstance(free, Mapping):
        free = {}
    if not isinstance(total, Mapping):
        total = {}

    assets = set(("USDT", "BTC", "ETH", "BNB"))
    assets.update(asset for asset, amount in total.items() if (_number(amount) or 0) > 0)
    values = []
    total_value = 0.0
    complete = True
    for asset in sorted(assets):
        free_amount = _number(free.get(asset)) or 0.0
        total_amount = _number(total.get(asset)) or 0.0
        value_usdt = None
        if asset == "USDT":
            value_usdt = total_amount
        elif total_amount <= 0:
            value_usdt = 0.0
        elif total_amount > 0:
            try:
                ticker = exchange.fetch_ticker(f"{asset}/USDT")
                price = _number(ticker.get("last")) if isinstance(ticker, Mapping) else None
                if price is not None and price > 0:
                    value_usdt = total_amount * price
            except (ccxt.BaseError, OSError, TimeoutError):
                value_usdt = None
        if value_usdt is None:
            complete = False
        else:
            total_value += value_usdt
        values.append(
            {
                "asset": asset,
                "free": round(free_amount, 8),
                "total": round(total_amount, 8),
                "value_usdt": round(value_usdt, 8) if value_usdt is not None else None,
            }
        )

    return {
        "available": True,
        "quote_currency": "USDT",
        "complete_valuation": complete,
        "portfolio_value_quote": round(total_value, 8),
        "balances": values,
    }


def _account_balances_snapshot() -> dict[str, Any]:
    return _fetch_testnet_portfolio()


def _report_markdown(report: Mapping[str, Any]) -> str:
    portfolio = report.get("testnet_portfolio", {})
    balances = portfolio.get("balances", []) if isinstance(portfolio, Mapping) else []
    lines = [
        "# Autopilot Report",
        "",
        f"- Generated: {report['generated_at']}",
        f"- Period: {report['period_hours']} hours from {report['period_start']}",
        f"- Total cycles: {report['total_cycles']}",
        f"- LLM calls: {report['llm_calls']}",
        f"- LLM skipped cycles: {report['llm_skipped_cycles']}",
        f"- Token-saved cycles: {report['token_saved_cycles']}",
        f"- Executed demo buys: {report['executed_demo_buys']}",
        f"- Executed demo sells: {report['executed_demo_sells']}",
        "",
        "## Current Binance Spot Testnet Portfolio",
        "",
    ]
    if not portfolio.get("available"):
        lines.append(str(portfolio.get("reason", "Portfolio unavailable.")))
    else:
        lines.extend(
            [
                f"- Estimated value: {portfolio.get('portfolio_value_quote', 0)} USDT",
                f"- Complete valuation: {portfolio.get('complete_valuation', False)}",
                "",
                "| Asset | Free | Total | Value (USDT) |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for balance in balances:
            lines.append(
                f"| {balance['asset']} | {balance['free']} | {balance['total']} | "
                f"{balance['value_usdt'] if balance['value_usdt'] is not None else 'unavailable'} |"
            )
    return "\n".join(lines) + "\n"


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if timestamp.tzinfo is None:
        return timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _run_continuously(force_first: bool = False) -> int:
    if not AUTOPILOT_ENABLED:
        print("Autopilot is disabled; set AUTOPILOT_ENABLED=True to start the worker.")
        return 0
    if not USE_TESTNET:
        print("Autopilot is restricted to Binance Spot Testnet.", file=sys.stderr)
        return 2

    try:
        last_report = _parse_timestamp(
            (read_latest_report() or {}).get("generated_at")
        )
    except EventLogError as error:
        print(str(error), file=sys.stderr, flush=True)
        last_report = None
    force_next = force_first
    print(
        f"Autopilot running on Binance Spot Testnet; polling every {LOOP_INTERVAL_SECONDS}s.",
        flush=True,
    )
    try:
        while True:
            run_cycle(force=force_next)
            force_next = False
            now = _utc_now()
            if last_report is None or now - last_report >= timedelta(
                minutes=REPORT_INTERVAL_MINUTES
            ):
                try:
                    report = build_periodic_report(hours=24)
                    last_report = _parse_timestamp(report.get("generated_at"))
                    print("Periodic autopilot report saved.", flush=True)
                except Exception as error:
                    print(
                        f"Periodic report failed ({type(error).__name__}); will retry later.",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_report = now - timedelta(
                        minutes=max(0, REPORT_INTERVAL_MINUTES - 5)
                    )
            time.sleep(LOOP_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("Autopilot stopped by user.", flush=True)
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run one analysis/risk cycle and exit without enabling autonomous execution.",
    )
    parser.add_argument(
        "--force-llm",
        action="store_true",
        help="Bypass the movement pre-check for a single cycle (hourly cap still applies).",
    )
    parser.add_argument(
        "--report-now",
        action="store_true",
        help="Generate and save a 24-hour report, then exit.",
    )
    args = parser.parse_args()

    if args.report_now:
        print(json.dumps(build_periodic_report(hours=24), indent=2, allow_nan=False))
        return 0
    if args.once:
        print(json.dumps(run_cycle(force=args.force_llm), indent=2, allow_nan=False))
        return 0
    return _run_continuously(force_first=args.force_llm)


if __name__ == "__main__":
    raise SystemExit(main())
