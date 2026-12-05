"""Verify execution safety without submitting orders by default."""

import argparse
import json
import sys
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from unit_test_support import isolate_test_environment

if __name__ != "__main__" or "--live-testnet" not in sys.argv:
    isolate_test_environment()

from agents import execute_demo_order
from config import ALLOW_TESTNET_EXECUTION, MIN_RISK_REWARD
from data.market_data import get_market_snapshot


FIXED_NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def _market_snapshot(
    *,
    price: float = 60000.0,
    candle_open: datetime | None = None,
) -> dict:
    candle_open = candle_open or FIXED_NOW - timedelta(hours=1)
    return {
        "symbol": "BTC/USDT",
        "timeframe": "1h",
        "last_closed_timestamp": candle_open.isoformat().replace("+00:00", "Z"),
        "last_close_price": price,
    }


class FakeExchange:
    def __init__(self) -> None:
        self.sandbox = False
        self.create_order_calls = 0
        self.balance = {"free": {"BTC": 0.1, "USDT": 500.0}}
        self.ticker = {
            "timestamp": int(FIXED_NOW.timestamp() * 1000),
            "ask": 60000.0,
            "bid": 60000.0,
        }

    def set_sandbox_mode(self, enabled: bool) -> None:
        self.sandbox = enabled

    def load_markets(self) -> dict:
        return {
            "BTC/USDT": {
                "info": {"quoteOrderQtyMarketAllowed": True},
                "limits": {
                    "amount": {"min": 0.00001},
                    "cost": {"min": 5.0},
                }
            }
        }

    def amount_to_precision(self, symbol: str, amount: float) -> str:
        return f"{amount:.5f}"

    def create_order(self, *args, **kwargs):
        self.create_order_calls += 1
        raise AssertionError("Dry-run must never submit an order.")

    def fetch_balance(self) -> dict:
        return self.balance

    def fetch_ticker(self, symbol: str) -> dict:
        return self.ticker


class OrderRecordingExchange(FakeExchange):
    def __init__(self) -> None:
        super().__init__()
        self.orders = []

    def create_order(
        self,
        symbol: str,
        order_type: str,
        side: str,
        amount: float,
        price: float | None = None,
        params: dict | None = None,
    ) -> dict:
        self.create_order_calls += 1
        self.orders.append((symbol, order_type, side, amount, price, params or {}))
        return {"id": "mock-order-1"}


def _approved_sample(price: float = 60000.0) -> dict:
    base_size = 0.001
    return {
        "symbol": "BTC/USDT",
        "timeframe": "1h",
        "source_signal": "BUY",
        "source_confidence": 90,
        "decision": "APPROVED",
        "approved": True,
        "position_size_base": base_size,
        "position_size_quote": base_size * price,
        "entry_price": price,
    }


class ExecutionSafetyTests(unittest.TestCase):
    def test_hold_decision_skips_without_initializing_exchange(self) -> None:
        decision = {
            "symbol": "BTC/USDT",
            "decision": "HOLD",
            "approved": False,
            "source_signal": "HOLD",
        }
        with patch("agents.execution_agent.ccxt.binance") as binance:
            result = execute_demo_order(decision)

        self.assertEqual(result["status"], "SKIPPED")
        binance.assert_not_called()

    def test_execution_skips_when_testnet_execution_is_not_enabled(self) -> None:
        with (
            patch("agents.execution_agent.USE_TESTNET", True),
            patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", False),
            patch("agents.execution_agent.ccxt.binance") as binance,
        ):
            result = execute_demo_order(
                _approved_sample(),
                market_snapshot={
                    "symbol": "BTC/USDT",
                    "timeframe": "1h",
                    "last_close_price": 60000.0,
                },
            )

        self.assertEqual(result["status"], "SKIPPED")
        binance.assert_not_called()

    def test_execution_skips_when_testnet_mode_is_disabled(self) -> None:
        with (
            patch("agents.execution_agent.USE_TESTNET", False),
            patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
            patch("agents.execution_agent.ccxt.binance") as binance,
        ):
            result = execute_demo_order(
                _approved_sample(),
                market_snapshot={
                    "symbol": "BTC/USDT",
                    "timeframe": "1h",
                    "last_close_price": 60000.0,
                },
            )

        self.assertEqual(result["status"], "SKIPPED")
        binance.assert_not_called()

    def test_dry_run_validates_with_fake_exchange_without_submitting(self) -> None:
        exchange = FakeExchange()
        with (
            patch("agents.execution_agent.USE_TESTNET", True),
            patch("agents.execution_agent.ccxt.binance", return_value=exchange),
        ):
            result = execute_demo_order(
                _approved_sample(),
                market_snapshot={
                    "symbol": "BTC/USDT",
                    "timeframe": "1h",
                    "last_close_price": 60000.0,
                },
                dry_run=True,
            )

        self.assertEqual(result["status"], "DRY_RUN")
        self.assertTrue(exchange.sandbox)
        self.assertEqual(exchange.create_order_calls, 0)

    def test_enabled_execution_requests_capped_market_quote_order_from_fake(self) -> None:
        exchange = OrderRecordingExchange()
        with (
            patch("agents.execution_agent.USE_TESTNET", True),
            patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
            patch("agents.execution_agent.EXCHANGE_API_KEY", "unit-test-key"),
            patch("agents.execution_agent.EXCHANGE_SECRET_KEY", "unit-test-secret"),
            patch("agents.execution_agent._utc_now", return_value=FIXED_NOW),
            patch("agents.execution_agent.ccxt.binance", return_value=exchange),
        ):
            result = execute_demo_order(
                _approved_sample(),
                market_snapshot=_market_snapshot(),
                dry_run=False,
            )

        self.assertEqual(result["status"], "EXECUTED")
        self.assertEqual(result["order_id"], "mock-order-1")
        self.assertEqual(
            exchange.orders,
            [
                (
                    "BTC/USDT",
                    "market",
                    "buy",
                    50.0,
                    None,
                    {"quoteOrderQty": 50.0},
                )
            ],
        )
        self.assertLessEqual(result["estimated_cost"], 50.0)
        self.assertIn("final fill cost and fees may differ", result["reasons"][0])
        self.assertTrue(exchange.sandbox)

    def test_sell_without_sufficient_base_balance_never_submits(self) -> None:
        exchange = FakeExchange()
        exchange.balance = {"free": {"BTC": 0.0001, "USDT": 500.0}}
        decision = {**_approved_sample(), "source_signal": "SELL"}
        with (
            patch("agents.execution_agent.USE_TESTNET", True),
            patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
            patch("agents.execution_agent.EXCHANGE_API_KEY", "unit-test-key"),
            patch("agents.execution_agent.EXCHANGE_SECRET_KEY", "unit-test-secret"),
            patch("agents.execution_agent._utc_now", return_value=FIXED_NOW),
            patch("agents.execution_agent.ccxt.binance", return_value=exchange),
        ):
            result = execute_demo_order(
                decision,
                market_snapshot=_market_snapshot(),
            )

        self.assertEqual(result["status"], "FAILED")
        self.assertIn("base-asset balance", result["reasons"][0])
        self.assertEqual(exchange.create_order_calls, 0)

    def test_stale_snapshot_or_ticker_never_submits(self) -> None:
        stale_snapshot = _market_snapshot(
            candle_open=FIXED_NOW - timedelta(hours=3)
        )
        stale_ticker = {
            **FakeExchange().ticker,
            "timestamp": int((FIXED_NOW - timedelta(minutes=1)).timestamp() * 1000),
        }
        for snapshot, ticker in (
            (stale_snapshot, None),
            (_market_snapshot(), stale_ticker),
        ):
            with self.subTest(
                snapshot_timestamp=snapshot["last_closed_timestamp"], ticker=ticker
            ):
                exchange = FakeExchange()
                if ticker is not None:
                    exchange.ticker = ticker
                with (
                    patch("agents.execution_agent.USE_TESTNET", True),
                    patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
                    patch("agents.execution_agent.EXCHANGE_API_KEY", "unit-test-key"),
                    patch("agents.execution_agent.EXCHANGE_SECRET_KEY", "unit-test-secret"),
                    patch("agents.execution_agent._utc_now", return_value=FIXED_NOW),
                    patch("agents.execution_agent.ccxt.binance", return_value=exchange),
                ):
                    result = execute_demo_order(
                        _approved_sample(), market_snapshot=snapshot
                    )

                self.assertEqual(result["status"], "FAILED")
                self.assertEqual(exchange.create_order_calls, 0)

    def test_non_finite_size_or_price_never_submits(self) -> None:
        cases = (
            (
                "NaN snapshot price",
                _approved_sample(),
                _market_snapshot(price=float("nan")),
                None,
            ),
            (
                "infinite snapshot price",
                _approved_sample(),
                _market_snapshot(price=float("inf")),
                None,
            ),
            (
                "NaN ticker price",
                _approved_sample(),
                _market_snapshot(),
                {"ask": float("nan")},
            ),
            (
                "infinite ticker price",
                _approved_sample(),
                _market_snapshot(),
                {"ask": float("inf")},
            ),
            (
                "infinite base size",
                {**_approved_sample(), "position_size_base": float("inf")},
                _market_snapshot(),
                None,
            ),
            (
                "NaN base size",
                {**_approved_sample(), "position_size_base": float("nan")},
                _market_snapshot(),
                None,
            ),
            (
                "NaN quote size",
                {**_approved_sample(), "position_size_quote": float("nan")},
                _market_snapshot(),
                None,
            ),
            (
                "infinite quote size",
                {**_approved_sample(), "position_size_quote": float("inf")},
                _market_snapshot(),
                None,
            ),
        )
        for label, decision, snapshot, ticker_update in cases:
            with self.subTest(case=label):
                exchange = FakeExchange()
                if ticker_update is not None:
                    exchange.ticker.update(ticker_update)
                with (
                    patch("agents.execution_agent.USE_TESTNET", True),
                    patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
                    patch("agents.execution_agent.EXCHANGE_API_KEY", "unit-test-key"),
                    patch("agents.execution_agent.EXCHANGE_SECRET_KEY", "unit-test-secret"),
                    patch("agents.execution_agent._utc_now", return_value=FIXED_NOW),
                    patch("agents.execution_agent.ccxt.binance", return_value=exchange),
                ):
                    result = execute_demo_order(decision, market_snapshot=snapshot)

                self.assertEqual(result["status"], "FAILED")
                self.assertEqual(exchange.create_order_calls, 0)

    def test_valid_sell_uses_capped_market_quote_order(self) -> None:
        exchange = OrderRecordingExchange()
        decision = {**_approved_sample(), "source_signal": "SELL"}
        with (
            patch("agents.execution_agent.USE_TESTNET", True),
            patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
            patch("agents.execution_agent.EXCHANGE_API_KEY", "unit-test-key"),
            patch("agents.execution_agent.EXCHANGE_SECRET_KEY", "unit-test-secret"),
            patch("agents.execution_agent._utc_now", return_value=FIXED_NOW),
            patch("agents.execution_agent.ccxt.binance", return_value=exchange),
        ):
            result = execute_demo_order(decision, market_snapshot=_market_snapshot())

        self.assertEqual(result["status"], "EXECUTED")
        self.assertEqual(exchange.orders[0][1:4], ("market", "sell", 50.0))
        self.assertEqual(exchange.orders[0][5], {"quoteOrderQty": 50.0})

    def test_insufficient_quote_balance_never_submits(self) -> None:
        exchange = FakeExchange()
        exchange.balance = {"free": {"BTC": 0.1, "USDT": 49.99}}
        with (
            patch("agents.execution_agent.USE_TESTNET", True),
            patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
            patch("agents.execution_agent.EXCHANGE_API_KEY", "unit-test-key"),
            patch("agents.execution_agent.EXCHANGE_SECRET_KEY", "unit-test-secret"),
            patch("agents.execution_agent._utc_now", return_value=FIXED_NOW),
            patch("agents.execution_agent.ccxt.binance", return_value=exchange),
        ):
            result = execute_demo_order(
                _approved_sample(), market_snapshot=_market_snapshot()
            )

        self.assertEqual(result["status"], "FAILED")
        self.assertIn("quote-asset balance is insufficient", result["reasons"][0])
        self.assertEqual(exchange.create_order_calls, 0)

    def test_oversized_approval_is_clamped_using_fresh_price(self) -> None:
        exchange = OrderRecordingExchange()
        exchange.ticker["ask"] = 100000.0
        decision = {
            **_approved_sample(),
            "position_size_base": 0.1,
            "position_size_quote": 10000.0,
        }
        with (
            patch("agents.execution_agent.USE_TESTNET", True),
            patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
            patch("agents.execution_agent.EXCHANGE_API_KEY", "unit-test-key"),
            patch("agents.execution_agent.EXCHANGE_SECRET_KEY", "unit-test-secret"),
            patch("agents.execution_agent._utc_now", return_value=FIXED_NOW),
            patch("agents.execution_agent.ccxt.binance", return_value=exchange),
        ):
            result = execute_demo_order(decision, market_snapshot=_market_snapshot())

        self.assertEqual(result["status"], "EXECUTED")
        self.assertEqual(exchange.orders[0][1], "market")
        self.assertEqual(exchange.orders[0][3], 50.0)
        self.assertEqual(exchange.orders[0][5], {"quoteOrderQty": 50.0})
        self.assertLessEqual(result["estimated_cost"], 50.0)

    def test_execution_fails_closed_when_quote_order_qty_is_unsupported(self) -> None:
        exchange = OrderRecordingExchange()
        exchange.load_markets = lambda: {
            "BTC/USDT": {
                "info": {"quoteOrderQtyMarketAllowed": False},
                "limits": {"amount": {"min": 0.00001}, "cost": {"min": 5.0}},
            }
        }
        with (
            patch("agents.execution_agent.USE_TESTNET", True),
            patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
            patch("agents.execution_agent.EXCHANGE_API_KEY", "unit-test-key"),
            patch("agents.execution_agent.EXCHANGE_SECRET_KEY", "unit-test-secret"),
            patch("agents.execution_agent._utc_now", return_value=FIXED_NOW),
            patch("agents.execution_agent.ccxt.binance", return_value=exchange),
        ):
            result = execute_demo_order(
                _approved_sample(), market_snapshot=_market_snapshot()
            )

        self.assertEqual(result["status"], "FAILED")
        self.assertIn("quote-sized market orders", result["reasons"][0])
        self.assertEqual(exchange.create_order_calls, 0)


def _run_safety_checks() -> dict:
    hold_decision = {
        "symbol": "BTC/USDT",
        "decision": "HOLD",
        "approved": False,
        "source_signal": "HOLD",
    }
    hold_result = execute_demo_order(hold_decision)
    assert hold_result["status"] == "SKIPPED"

    approved = _approved_sample()
    with patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", False):
        disabled_result = execute_demo_order(approved, market_snapshot={"last_close_price": 60000.0})
    assert disabled_result["status"] == "SKIPPED"

    fake_exchange = FakeExchange()
    with patch("agents.execution_agent.ccxt.binance", return_value=fake_exchange):
        dry_run_result = execute_demo_order(
            approved,
            market_snapshot={
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "last_close_price": 60000.0,
            },
            dry_run=True,
        )
    assert dry_run_result["status"] == "DRY_RUN"
    assert fake_exchange.sandbox and fake_exchange.create_order_calls == 0

    sell_decision = {
        **_approved_sample(),
        "source_signal": "SELL",
    }
    sell_exchange = FakeExchange()
    sell_exchange.balance = {"free": {"BTC": 0.0001, "USDT": 500.0}}
    with (
        patch("agents.execution_agent.USE_TESTNET", True),
        patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
        patch("agents.execution_agent.EXCHANGE_API_KEY", "test-key"),
        patch("agents.execution_agent.EXCHANGE_SECRET_KEY", "test-secret"),
        patch("agents.execution_agent._utc_now", return_value=FIXED_NOW),
        patch("agents.execution_agent.ccxt.binance", return_value=sell_exchange),
    ):
        sell_balance_result = execute_demo_order(
            sell_decision,
            market_snapshot=_market_snapshot(),
            dry_run=False,
        )
    assert sell_balance_result["status"] == "FAILED"
    assert "base-asset balance" in sell_balance_result["reasons"][0]
    assert sell_exchange.create_order_calls == 0
    return {
        "hold": hold_result,
        "execution_disabled": disabled_result,
        "dry_run": dry_run_result,
        "insufficient_sell_balance": sell_balance_result,
    }


def _run_explicit_testnet_order() -> dict:
    if not ALLOW_TESTNET_EXECUTION:
        return {
            "status": "SKIPPED",
            "reasons": [
                "Set ALLOW_TESTNET_EXECUTION=True and pass --live-testnet to opt in."
            ],
        }

    snapshot = get_market_snapshot()
    price = float(snapshot["last_close_price"])
    atr = float(snapshot["indicators"]["ATR_14"])
    risk_decision = {
        **_approved_sample(price),
        "position_size_base": min(0.0002, 50.0 / price),
        "position_size_quote": min(0.0002, 50.0 / price) * price,
        "entry_price": price,
        "stop_loss": price - atr,
        "take_profit": price + atr * MIN_RISK_REWARD,
    }
    return execute_demo_order(
        risk_decision,
        market_snapshot=snapshot,
        dry_run=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live-testnet",
        action="store_true",
        help="Submit one small market order on Spot Testnet (also requires ALLOW_TESTNET_EXECUTION=True).",
    )
    args = parser.parse_args()

    results = {"safety_checks": _run_safety_checks()}
    if args.live_testnet:
        results["live_testnet"] = _run_explicit_testnet_order()
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
