"""Offline tests for persistent autopilot pre-checks and reporting."""

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from unit_test_support import isolate_test_environment

isolate_test_environment()

import autopilot


def _snapshot(candle: str = "2025-01-01T01:00:00Z") -> dict:
    return {
        "symbol": "BTC/USDT",
        "timeframe": "1h",
        "last_closed_timestamp": candle,
        "last_close_price": 100.0,
        "indicators": {
            "EMA_20": 99.0,
            "EMA_50": 98.0,
            "RSI_14": 51.0,
            "MACD": 0.5,
            "ATR_14": 1.0,
        },
        "support_resistance": {"support": 97.0, "resistance": 103.0},
    }


def _hold_risk(*args, **kwargs) -> dict:
    return {"approved": False, "decision": "HOLD", "reasons": ["Test hold."]}


class FakeExchange:
    def __init__(self) -> None:
        self.sandbox_enabled = False

    def set_sandbox_mode(self, enabled: bool) -> None:
        self.sandbox_enabled = enabled

    def fetch_balance(self) -> dict:
        return {
            "free": {"USDT": 20.0, "BTC": 0.1},
            "total": {"USDT": 20.0, "BTC": 0.1},
        }

    def fetch_ticker(self, symbol: str) -> dict:
        return {"last": 100.0 if symbol == "BTC/USDT" else 1.0}


class AutopilotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixed_now = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)
        clock_patch = patch.object(autopilot, "_utc_now", return_value=self.fixed_now)
        clock_patch.start()
        self.addCleanup(clock_patch.stop)

        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.events_path = root / "events.jsonl"
        self.report_json_path = root / "latest_report.json"
        self.report_md_path = root / "latest_report.md"
        self.path_patches = [
            patch.object(autopilot, "EVENT_LOG_PATH", self.events_path),
            patch.object(autopilot, "REPORT_JSON_PATH", self.report_json_path),
            patch.object(autopilot, "REPORT_MARKDOWN_PATH", self.report_md_path),
        ]
        for path_patch in self.path_patches:
            path_patch.start()
            self.addCleanup(path_patch.stop)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _prior_analysis_event(self, candle: str) -> dict:
        return {
            "event_type": "CYCLE",
            "timestamp": autopilot._utc_now().isoformat().replace("+00:00", "Z"),
            "symbol": "BTC/USDT",
            "timeframe": "1h",
            "candle_timestamp": candle,
            "llm_called": True,
            "signal": "HOLD",
            "risk_decision": {"decision": "HOLD", "approved": False},
            "execution_status": "SKIPPED",
            "market_reference": autopilot._market_reference(_snapshot(candle)),
        }

    def test_continuous_worker_does_not_run_when_autopilot_is_disabled(self) -> None:
        with (
            patch.object(autopilot, "AUTOPILOT_ENABLED", False),
            patch.object(autopilot, "run_cycle") as run_cycle,
        ):
            result = autopilot._run_continuously()

        self.assertEqual(result, 0)
        run_cycle.assert_not_called()

    def test_continuous_worker_rejects_non_testnet_configuration(self) -> None:
        with (
            patch.object(autopilot, "AUTOPILOT_ENABLED", True),
            patch.object(autopilot, "USE_TESTNET", False),
            patch.object(autopilot, "run_cycle") as run_cycle,
        ):
            result = autopilot._run_continuously()

        self.assertEqual(result, 2)
        run_cycle.assert_not_called()

    def test_unchanged_market_skips_llm_and_persists_token_saved_event(self) -> None:
        snapshot = _snapshot()
        autopilot.append_event(self._prior_analysis_event(snapshot["last_closed_timestamp"]))
        with (
            patch.object(autopilot, "get_market_snapshot", return_value=snapshot),
            patch.object(autopilot, "evaluate_risk", side_effect=_hold_risk),
            patch.object(autopilot, "analyze_market") as analyze,
            patch.object(autopilot, "LLM_API_KEY", "configured"),
        ):
            event = autopilot.run_cycle()

        analyze.assert_not_called()
        self.assertEqual(event["event_type"], "TOKEN_SAVED")
        self.assertEqual(event["token_saved_reason"], "no_new_candle_and_change_below_threshold")
        stored = [json.loads(line) for line in self.events_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(stored[-1]["signal"], "HOLD")
        self.assertFalse(stored[-1]["llm_called"])

    def test_hourly_cap_prevents_llm_call_even_for_a_new_candle(self) -> None:
        previous = self._prior_analysis_event("2025-01-01T01:00:00Z")
        previous["llm_call_id"] = "previous-call"
        autopilot.append_event({**previous, "event_type": "LLM_ATTEMPT"})
        autopilot.append_event(previous)
        snapshot = _snapshot("2025-01-01T02:00:00Z")
        with (
            patch.object(autopilot, "get_market_snapshot", return_value=snapshot),
            patch.object(autopilot, "evaluate_risk", side_effect=_hold_risk),
            patch.object(autopilot, "analyze_market") as analyze,
            patch.object(autopilot, "LLM_API_KEY", "configured"),
            patch.object(autopilot, "MAX_LLM_CALLS_PER_HOUR", 1),
        ):
            event = autopilot.run_cycle()

        analyze.assert_not_called()
        self.assertEqual(event["token_saved_reason"], "max_llm_calls_per_hour")

    def test_forced_analysis_persists_event_without_order_execution(self) -> None:
        with (
            patch.object(autopilot, "get_market_snapshot", return_value=_snapshot()),
            patch.object(autopilot, "analyze_market", return_value={"signal": "HOLD"}),
            patch.object(autopilot, "evaluate_risk", side_effect=_hold_risk),
            patch.object(autopilot, "execute_demo_order") as execute,
            patch.object(autopilot, "AUTOPILOT_ENABLED", False),
            patch.object(autopilot, "LLM_API_KEY", "configured"),
        ):
            event = autopilot.run_cycle(force=True)

        execute.assert_not_called()
        self.assertTrue(event["llm_called"])
        persisted = json.loads(self.events_path.read_text(encoding="utf-8").splitlines()[-1])
        self.assertEqual(persisted["execution_status"], "SKIPPED")
        self.assertEqual(persisted["signal"], "HOLD")

    def test_approved_setup_reaches_executor_only_with_all_safety_gates(self) -> None:
        approved = {
            "approved": True,
            "decision": "APPROVED",
            "source_signal": "SELL",
            "reasons": [],
        }
        with (
            patch.object(autopilot, "get_market_snapshot", return_value=_snapshot()),
            patch.object(
                autopilot,
                "analyze_market",
                return_value={"signal": "SELL", "confidence": 90},
            ),
            patch.object(autopilot, "evaluate_risk", return_value=approved),
            patch.object(
                autopilot,
                "execute_demo_order",
                return_value={
                    "status": "FAILED",
                    "order_id": None,
                    "reasons": ["Available base-asset balance is insufficient."],
                },
            ) as execute,
            patch.object(autopilot, "AUTOPILOT_ENABLED", True),
            patch.object(autopilot, "USE_TESTNET", True),
            patch.object(autopilot, "ALLOW_TESTNET_EXECUTION", True),
            patch.object(autopilot, "LLM_API_KEY", "configured"),
        ):
            event = autopilot.run_cycle(force=True)

        execute.assert_called_once()
        self.assertEqual(execute.call_args.args[0], approved)
        self.assertEqual(event["signal"], "SELL")
        self.assertEqual(event["execution_status"], "FAILED")

    def test_periodic_report_summarizes_events_and_writes_json_and_markdown(self) -> None:
        now = autopilot._utc_now().isoformat().replace("+00:00", "Z")
        autopilot.append_event(
            {
                "event_type": "LLM_ATTEMPT",
                "timestamp": now,
                "llm_called": True,
                "llm_call_id": "report-call",
                "signal": None,
                "execution_status": "PENDING",
            }
        )
        autopilot.append_event(
            {
                "event_type": "CYCLE",
                "timestamp": now,
                "llm_called": True,
                "llm_call_id": "report-call",
                "signal": "BUY",
                "execution_status": "EXECUTED",
            }
        )
        autopilot.append_event(
            {
                "event_type": "TOKEN_SAVED",
                "timestamp": now,
                "llm_called": False,
                "token_saved_reason": "under_threshold",
                "signal": "HOLD",
                "execution_status": "SKIPPED",
            }
        )
        exchange = FakeExchange()
        with (
            patch.object(autopilot, "ccxt") as ccxt_mock,
            patch.object(autopilot, "USE_TESTNET", True),
            patch.object(autopilot, "EXCHANGE_API_KEY", "test-key"),
            patch.object(autopilot, "EXCHANGE_SECRET_KEY", "test-secret"),
        ):
            ccxt_mock.binance.return_value = exchange
            report = autopilot.build_periodic_report(hours=24)

        self.assertTrue(exchange.sandbox_enabled)
        self.assertEqual(report["total_cycles"], 2)
        self.assertEqual(report["llm_calls"], 1)
        self.assertEqual(report["token_saved_cycles"], 1)
        self.assertEqual(report["executed_demo_buys"], 1)
        self.assertTrue(self.report_json_path.exists())
        self.assertIn("Autopilot Report", self.report_md_path.read_text(encoding="utf-8"))
        self.assertEqual(autopilot.read_latest_report()["total_cycles"], 2)


if __name__ == "__main__":
    unittest.main()
