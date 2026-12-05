"""Offline tests for deterministic risk checks and mocked balance retrieval."""

import unittest
from unittest.mock import patch

from unit_test_support import isolate_test_environment

isolate_test_environment()

import agents.risk_manager as risk_manager


SNAPSHOT = {
    "symbol": "BTC/USDT",
    "timeframe": "1h",
    "last_close_price": 100.0,
    "indicators": {"ATR_14": 2.0},
}


def _buy_analysis() -> dict:
    return {
        "symbol": "BTC/USDT",
        "timeframe": "1h",
        "signal": "BUY",
        "confidence": 90,
        "risk_levels": {
            "suggested_entry": 100.0,
            "stop_loss": 98.0,
            "take_profit": 103.0,
        },
    }


class FakeBalanceExchange:
    def __init__(self) -> None:
        self.sandbox = False
        self.balance_calls = 0

    def set_sandbox_mode(self, enabled: bool) -> None:
        self.sandbox = enabled

    def fetch_balance(self) -> dict:
        self.balance_calls += 1
        return {"free": {"USDT": 500.0}}


class RiskManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = (
            ("MIN_CONFIDENCE", 60),
            ("MIN_RISK_REWARD", 1.5),
            ("MAX_ATR_PCT", 8.0),
            ("RISK_PER_TRADE_PCT", 1.0),
        )
        self.patches = [
            patch.object(risk_manager, name, value) for name, value in self.settings
        ]
        for settings_patch in self.patches:
            settings_patch.start()
            self.addCleanup(settings_patch.stop)

    def test_hold_signal_is_never_sized(self) -> None:
        analysis = {**_buy_analysis(), "signal": "HOLD"}
        result = risk_manager.evaluate_risk(
            analysis, market_snapshot=SNAPSHOT, account_balance=1000.0
        )

        self.assertEqual(result["decision"], "HOLD")
        self.assertFalse(result["approved"])
        self.assertEqual(result["position_size_quote"], 0.0)

    def test_valid_buy_is_approved_with_deterministic_position_size(self) -> None:
        result = risk_manager.evaluate_risk(
            _buy_analysis(), market_snapshot=SNAPSHOT, account_balance=1000.0
        )

        self.assertEqual(result["decision"], "APPROVED")
        self.assertTrue(result["approved"])
        self.assertEqual(result["risk_amount_quote"], 10.0)
        self.assertEqual(result["position_size_quote"], 500.0)
        self.assertEqual(result["position_size_base"], 5.0)
        self.assertEqual(result["risk_reward_ratio"], 1.5)

    def test_configured_risk_above_hard_limit_is_capped(self) -> None:
        with patch.object(risk_manager, "RISK_PER_TRADE_PCT", 8.0):
            result = risk_manager.evaluate_risk(
                _buy_analysis(), market_snapshot=SNAPSHOT, account_balance=1000.0
            )

        self.assertEqual(result["decision"], "APPROVED")
        self.assertEqual(result["risk_amount_quote"], 10.0)
        self.assertIn("capped at the 1% hard maximum", result["reasons"][0])

    def test_low_confidence_is_rejected(self) -> None:
        analysis = {**_buy_analysis(), "confidence": 59}
        result = risk_manager.evaluate_risk(
            analysis, market_snapshot=SNAPSHOT, account_balance=1000.0
        )

        self.assertEqual(result["decision"], "REJECTED")
        self.assertFalse(result["approved"])
        self.assertTrue(any("Confidence is below" in reason for reason in result["reasons"]))

    def test_sell_level_ordering_is_validated(self) -> None:
        analysis = {
            **_buy_analysis(),
            "signal": "SELL",
            "risk_levels": {
                "suggested_entry": 100.0,
                "stop_loss": 102.0,
                "take_profit": 97.0,
            },
        }
        result = risk_manager.evaluate_risk(
            analysis, market_snapshot=SNAPSHOT, account_balance=1000.0
        )

        self.assertEqual(result["decision"], "APPROVED")

    def test_actionable_signal_uses_mocked_testnet_balance_when_omitted(self) -> None:
        exchange = FakeBalanceExchange()
        with (
            patch.object(risk_manager, "USE_TESTNET", True),
            patch.object(risk_manager, "EXCHANGE_API_KEY", "unit-test-key"),
            patch.object(risk_manager, "EXCHANGE_SECRET_KEY", "unit-test-secret"),
            patch.object(risk_manager.ccxt, "binance", return_value=exchange),
        ):
            result = risk_manager.evaluate_risk(
                _buy_analysis(), market_snapshot=SNAPSHOT
            )

        self.assertEqual(result["decision"], "APPROVED")
        self.assertTrue(exchange.sandbox)
        self.assertEqual(exchange.balance_calls, 1)


if __name__ == "__main__":
    unittest.main()
