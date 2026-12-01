"""Verify execution safety without submitting orders by default."""

import argparse
import json
import sys
import unittest
from unittest.mock import patch

from unit_test_support import isolate_test_environment

if __name__ != "__main__" or "--live-testnet" not in sys.argv:
    isolate_test_environment()

from agents import execute_demo_order
from config import ALLOW_TESTNET_EXECUTION, MIN_RISK_REWARD
from data.market_data import get_market_snapshot


class FakeExchange:
    def __init__(self) -> None:
        self.sandbox = False
        self.create_order_calls = 0
        self.balance = {"free": {"BTC": 0.0001}}

    def set_sandbox_mode(self, enabled: bool) -> None:
        self.sandbox = enabled

    def load_markets(self) -> dict:
        return {
            "BTC/USDT": {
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


class OrderRecordingExchange(FakeExchange):
    def __init__(self) -> None:
        super().__init__()
        self.orders = []

    def create_order(self, symbol: str, order_type: str, side: str, amount: float) -> dict:
        self.create_order_calls += 1
        self.orders.append((symbol, order_type, side, amount))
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

    def test_enabled_execution_submits_only_to_recording_fake(self) -> None:
        exchange = OrderRecordingExchange()
        with (
            patch("agents.execution_agent.USE_TESTNET", True),
            patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
            patch("agents.execution_agent.EXCHANGE_API_KEY", "unit-test-key"),
            patch("agents.execution_agent.EXCHANGE_SECRET_KEY", "unit-test-secret"),
            patch("agents.execution_agent.ccxt.binance", return_value=exchange),
        ):
            result = execute_demo_order(
                _approved_sample(),
                market_snapshot={
                    "symbol": "BTC/USDT",
                    "timeframe": "1h",
                    "last_close_price": 60000.0,
                },
                dry_run=False,
            )

        self.assertEqual(result["status"], "EXECUTED")
        self.assertEqual(result["order_id"], "mock-order-1")
        self.assertEqual(exchange.orders, [("BTC/USDT", "market", "buy", 0.001)])
        self.assertTrue(exchange.sandbox)

    def test_sell_without_sufficient_base_balance_never_submits(self) -> None:
        exchange = FakeExchange()
        decision = {**_approved_sample(), "source_signal": "SELL"}
        with (
            patch("agents.execution_agent.USE_TESTNET", True),
            patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
            patch("agents.execution_agent.EXCHANGE_API_KEY", "unit-test-key"),
            patch("agents.execution_agent.EXCHANGE_SECRET_KEY", "unit-test-secret"),
            patch("agents.execution_agent.ccxt.binance", return_value=exchange),
        ):
            result = execute_demo_order(
                decision,
                market_snapshot={
                    "symbol": "BTC/USDT",
                    "timeframe": "1h",
                    "last_close_price": 60000.0,
                },
            )

        self.assertEqual(result["status"], "FAILED")
        self.assertIn("base-asset balance", result["reasons"][0])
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
    with (
        patch("agents.execution_agent.USE_TESTNET", True),
        patch("agents.execution_agent.ALLOW_TESTNET_EXECUTION", True),
        patch("agents.execution_agent.EXCHANGE_API_KEY", "test-key"),
        patch("agents.execution_agent.EXCHANGE_SECRET_KEY", "test-secret"),
        patch("agents.execution_agent.ccxt.binance", return_value=sell_exchange),
    ):
        sell_balance_result = execute_demo_order(
            sell_decision,
            market_snapshot={
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "last_close_price": 60000.0,
            },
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
