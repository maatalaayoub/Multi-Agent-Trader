"""Guarded Binance Spot Testnet execution with a no-order dry-run mode."""

import math
from collections.abc import Mapping
from typing import Any

import ccxt

from config import (
    ALLOW_TESTNET_EXECUTION,
    EXCHANGE_API_KEY,
    EXCHANGE_SECRET_KEY,
    USE_TESTNET,
)
from data.market_data import MarketDataError, get_market_snapshot


class ExecutionValidationError(ValueError):
    """Raised when an approved order fails local or exchange checks."""


def execute_demo_order(
    risk_decision: Mapping[str, Any],
    market_snapshot: Mapping[str, Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute an approved demo decision on Binance Spot Testnet only.

    Dry runs never include API credentials or submit orders. If testnet market
    metadata is unavailable, dry runs use local sizing checks and report that
    precision and exchange minimums could not be confirmed.
    """
    if not isinstance(risk_decision, Mapping):
        return _result("SKIPPED", None, None, None, None, ["Risk decision is invalid."])
    symbol = risk_decision.get("symbol")
    if not isinstance(symbol, str) or not symbol.strip():
        symbol = None
    else:
        symbol = symbol.strip()

    if (
        risk_decision.get("approved") is not True
        or risk_decision.get("decision") != "APPROVED"
    ):
        return _result(
            "SKIPPED",
            None,
            symbol,
            None,
            None,
            ["Risk decision is not approved; no order was submitted."],
        )

    source_signal = risk_decision.get("source_signal")
    side = (
        {"BUY": "buy", "SELL": "sell"}.get(source_signal)
        if isinstance(source_signal, str)
        else None
    )
    if side is None:
        return _result(
            "SKIPPED",
            None,
            symbol,
            None,
            None,
            ["Approved decision has no valid BUY or SELL source signal."],
        )

    amount = _positive_number(risk_decision.get("position_size_base"))
    quote_cap = _positive_number(risk_decision.get("position_size_quote"))
    if amount is None or quote_cap is None:
        return _result(
            "FAILED",
            None,
            symbol,
            side,
            None,
            ["Approved decision must include positive position sizing."],
        )

    if not dry_run and (not USE_TESTNET or not ALLOW_TESTNET_EXECUTION):
        reason = (
            "Execution is restricted to Binance Testnet."
            if not USE_TESTNET
            else "ALLOW_TESTNET_EXECUTION is false; no order was submitted."
        )
        return _result("SKIPPED", None, symbol, side, None, [reason])

    snapshot, snapshot_error = _resolve_snapshot(
        risk_decision, market_snapshot, allow_entry_fallback=dry_run
    )
    if snapshot_error:
        return _result("FAILED", None, symbol, side, None, [snapshot_error])

    price = _positive_number(snapshot.get("last_close_price")) if snapshot else None
    if price is None and dry_run:
        price = _positive_number(risk_decision.get("entry_price"))
    if price is None:
        return _result(
            "FAILED",
            None,
            symbol,
            side,
            None,
            ["A positive market reference price is required."],
        )

    amount = min(amount, quote_cap / price)
    if not math.isfinite(amount) or amount <= 0:
        return _result(
            "FAILED", None, symbol, side, None, ["Order amount is invalid."]
        )

    if dry_run:
        return _dry_run(symbol, side, amount, price, quote_cap)

    if not EXCHANGE_API_KEY or not EXCHANGE_SECRET_KEY:
        return _result(
            "FAILED",
            None,
            symbol,
            side,
            None,
            ["Binance Testnet API credentials are not configured."],
        )

    try:
        exchange = _new_exchange(authenticated=True)
        markets = exchange.load_markets()
        amount, cost = _prepare_order(exchange, markets, symbol, amount, price, quote_cap)
        if side == "sell":
            base_asset = symbol.split("/")[0]
            balance = exchange.fetch_balance()
            free_balances = balance.get("free") if isinstance(balance, Mapping) else None
            free_amount = (
                _positive_number(free_balances.get(base_asset))
                if isinstance(free_balances, Mapping)
                else None
            )
            if free_amount is None or amount > free_amount + 1e-12:
                raise ExecutionValidationError(
                    "Available base-asset balance is insufficient for this SELL."
                )
        order = exchange.create_order(symbol, "market", side, amount)
    except ccxt.BaseError as error:
        return _result(
            "FAILED",
            None,
            symbol,
            side,
            None,
            [f"Binance Testnet execution failed ({type(error).__name__})."],
        )
    except (ExecutionValidationError, TypeError, ValueError) as error:
        return _result("FAILED", None, symbol, side, None, [str(error)])

    order_id = order.get("id") if isinstance(order, Mapping) else None
    return _result(
        "EXECUTED",
        str(order_id) if order_id is not None else None,
        symbol,
        side,
        amount,
        ["Market order submitted to Binance Spot Testnet."],
        estimated_cost=cost,
    )


def _dry_run(
    symbol: str | None,
    side: str,
    amount: float,
    price: float,
    quote_cap: float,
) -> dict[str, Any]:
    if not USE_TESTNET:
        estimated_cost = amount * price
        if not math.isfinite(estimated_cost):
            return _result("FAILED", None, symbol, side, None, ["Estimated order cost is invalid."])
        return _result(
            "DRY_RUN",
            None,
            symbol,
            side,
            amount,
            ["Local sizing passed; exchange precision was not checked because testnet is disabled."],
            estimated_cost=estimated_cost,
        )

    try:
        exchange = _new_exchange(authenticated=False)
        markets = exchange.load_markets()
        amount, estimated_cost = _prepare_order(
            exchange, markets, symbol, amount, price, quote_cap
        )
    except ccxt.BaseError as error:
        estimated_cost = amount * price
        if not math.isfinite(estimated_cost):
            return _result("FAILED", None, symbol, side, None, ["Estimated order cost is invalid."])
        return _result(
            "DRY_RUN",
            None,
            symbol,
            side,
            amount,
            [
                f"Local sizing passed; testnet market metadata was unavailable ({type(error).__name__}), so precision/minimums were not verified."
            ],
            estimated_cost=estimated_cost,
        )
    except (ExecutionValidationError, TypeError, ValueError) as error:
        return _result("FAILED", None, symbol, side, None, [str(error)])

    return _result(
        "DRY_RUN",
        None,
        symbol,
        side,
        amount,
        ["Sizing, precision, and exchange minimum checks passed; no order was submitted."],
        estimated_cost=estimated_cost,
    )


def _new_exchange(authenticated: bool) -> ccxt.binance:
    if not USE_TESTNET:
        raise ExecutionValidationError("Execution is restricted to Binance Testnet.")
    options = {"enableRateLimit": True}
    if authenticated:
        options.update({"apiKey": EXCHANGE_API_KEY, "secret": EXCHANGE_SECRET_KEY})
    exchange = ccxt.binance(options)
    exchange.set_sandbox_mode(True)
    return exchange


def _prepare_order(
    exchange: ccxt.binance,
    markets: Mapping[str, Any],
    symbol: str | None,
    requested_amount: float,
    price: float,
    quote_cap: float,
) -> tuple[float, float]:
    if not symbol or symbol not in markets:
        raise ExecutionValidationError("Symbol is not available in testnet markets.")
    amount_text = exchange.amount_to_precision(symbol, requested_amount)
    try:
        amount = _positive_number(float(amount_text))
    except (TypeError, ValueError, OverflowError):
        amount = None
    if amount is None:
        raise ExecutionValidationError("Exchange precision produced an invalid amount.")
    if amount > requested_amount + 1e-12:
        raise ExecutionValidationError("Exchange precision would increase approved size.")

    estimated_cost = amount * price
    if not math.isfinite(estimated_cost) or estimated_cost <= 0:
        raise ExecutionValidationError("Estimated order cost is invalid.")
    if estimated_cost > quote_cap + 1e-8:
        raise ExecutionValidationError("Estimated order cost exceeds approved quote size.")

    market = markets[symbol]
    limits = market.get("limits", {}) if isinstance(market, Mapping) else {}
    amount_limits = limits.get("amount") if isinstance(limits, Mapping) else None
    cost_limits = limits.get("cost") if isinstance(limits, Mapping) else None
    amount_min = _nonnegative_number(
        amount_limits.get("min") if isinstance(amount_limits, Mapping) else None
    )
    cost_min = _nonnegative_number(
        cost_limits.get("min") if isinstance(cost_limits, Mapping) else None
    )
    if amount_min is not None and amount < amount_min:
        raise ExecutionValidationError("Order amount is below the exchange minimum.")
    if cost_min is not None and estimated_cost < cost_min:
        raise ExecutionValidationError("Estimated order cost is below the exchange minimum.")
    return amount, estimated_cost


def _resolve_snapshot(
    risk_decision: Mapping[str, Any],
    snapshot: Mapping[str, Any] | None,
    allow_entry_fallback: bool,
) -> tuple[Mapping[str, Any] | None, str | None]:
    symbol = risk_decision.get("symbol")
    timeframe = risk_decision.get("timeframe")
    if snapshot is None:
        if not USE_TESTNET and allow_entry_fallback:
            return {}, None
        try:
            snapshot = get_market_snapshot(
                symbol=symbol if isinstance(symbol, str) else None,
                timeframe=timeframe if isinstance(timeframe, str) else None,
            )
        except (MarketDataError, ValueError):
            if allow_entry_fallback:
                return {}, None
            return None, "Current market snapshot was unavailable."
    if not isinstance(snapshot, Mapping):
        if allow_entry_fallback:
            return {}, None
        return None, "Market snapshot is invalid."
    snapshot_symbol = snapshot.get("symbol")
    if isinstance(symbol, str) and isinstance(snapshot_symbol, str):
        if symbol != snapshot_symbol:
            return None, "Market snapshot symbol does not match the approved decision."
    decision_timeframe = risk_decision.get("timeframe")
    snapshot_timeframe = snapshot.get("timeframe")
    if isinstance(decision_timeframe, str) and isinstance(snapshot_timeframe, str):
        if decision_timeframe != snapshot_timeframe:
            return None, "Market snapshot timeframe does not match the approved decision."
    return snapshot, None


def _result(
    status: str,
    order_id: str | None,
    symbol: str | None,
    side: str | None,
    amount: float | None,
    reasons: list[str],
    *,
    estimated_cost: float | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "order_id": order_id,
        "symbol": symbol,
        "side": side,
        "amount": amount,
        "estimated_cost": (
            round(estimated_cost, 8) if estimated_cost is not None else None
        ),
        "reasons": reasons,
    }


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _positive_number(value: Any) -> float | None:
    number = _finite_number(value)
    return number if number is not None and number > 0 else None


def _nonnegative_number(value: Any) -> float | None:
    number = _finite_number(value)
    return number if number is not None and number >= 0 else None
