"""Offline tests for deterministic simulated Spot fills and accounting."""

import math
import socket
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd

from unit_test_support import isolate_test_environment

isolate_test_environment()

from backtest.data import HistoricalOHLCV
from backtest.decisions import TimestampedDecisionProvider
from backtest.simulator import (
    SimulatedSpotBroker,
    SimulationInputError,
    SpotSimulationConfig,
)


SYMBOL = "BTC/USDT"
TIMEFRAME = "1h"
START = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _history(bars: list[dict[str, float]]) -> HistoricalOHLCV:
    rows = []
    for index, values in enumerate(bars):
        open_price = values["open"]
        close_price = values.get("close", open_price)
        high = values.get("high", max(open_price, close_price))
        low = values.get("low", min(open_price, close_price))
        rows.append(
            {
                "symbol": SYMBOL,
                "timeframe": TIMEFRAME,
                "timestamp": START + timedelta(hours=index),
                "open": open_price,
                "high": high,
                "low": low,
                "close": close_price,
                "volume": values.get("volume", 100.0),
            }
        )
    candles = pd.DataFrame(rows)
    candles["timestamp"] = pd.to_datetime(candles["timestamp"], utc=True)
    return HistoricalOHLCV(
        symbol=SYMBOL,
        timeframe=TIMEFRAME,
        candles=candles,
        gaps=(),
    )


def _decision(
    candle_index: int,
    signal: str,
    *,
    risk_levels: dict[str, float | None] | None = None,
) -> dict[str, object]:
    decision: dict[str, object] = {
        "symbol": SYMBOL,
        "timeframe": TIMEFRAME,
        "decision_timestamp": (
            START + timedelta(hours=candle_index + 1)
        ).isoformat().replace("+00:00", "Z"),
        "signal": signal,
    }
    if risk_levels is not None:
        decision["risk_levels"] = risk_levels
    return decision


def _levels() -> dict[str, float]:
    return {"suggested_entry": 100.0, "stop_loss": 95.0, "take_profit": 110.0}


def _config(**overrides: float) -> SpotSimulationConfig:
    values: dict[str, float] = {
        "initial_capital": 1_000.0,
        "quote_order_size": 100.0,
        "taker_fee_rate": 0.0,
        "spread_bps": 0.0,
        "slippage_bps": 0.0,
        "max_participation_fraction": 1.0,
    }
    values.update(overrides)
    return SpotSimulationConfig(**values)


def _run(
    bars: list[dict[str, float]],
    decisions: list[dict[str, object]],
    config: SpotSimulationConfig | None = None,
) -> dict[str, object]:
    provider = TimestampedDecisionProvider(
        decisions,
        symbol=SYMBOL,
        timeframe=TIMEFRAME,
    )
    return SimulatedSpotBroker(config or _config()).run(_history(bars), provider)


class SimulatedSpotBrokerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.socket_patch = patch(
            "socket.socket",
            side_effect=AssertionError("Network access is forbidden in these tests."),
        )
        self.connection_patch = patch(
            "socket.create_connection",
            side_effect=AssertionError("Network access is forbidden in these tests."),
        )
        self.socket_patch.start()
        self.connection_patch.start()
        self.addCleanup(self.socket_patch.stop)
        self.addCleanup(self.connection_patch.stop)

    def test_numeric_configuration_requires_explicit_safe_finite_values(self) -> None:
        for invalid in (
            {"initial_capital": 0.0},
            {"initial_capital": float("inf")},
            {"initial_capital": 10**10_000},
            {"initial_capital": True},
            {"quote_order_size": 1_001.0},
            {"taker_fee_rate": float("nan")},
            {"taker_fee_rate": 0.11},
            {"spread_bps": -1.0},
            {"slippage_bps": 1_001.0},
            {"max_participation_fraction": 0.0},
            {"max_participation_fraction": 1.01},
        ):
            with self.subTest(invalid=invalid):
                values = {
                    "initial_capital": 1_000.0,
                    "quote_order_size": 100.0,
                    "taker_fee_rate": 0.0,
                    "spread_bps": 0.0,
                    "slippage_bps": 0.0,
                    "max_participation_fraction": 1.0,
                }
                values.update(invalid)
                with self.assertRaises(SimulationInputError):
                    SpotSimulationConfig(**values)

    def test_hold_decisions_leave_cash_and_inventory_unchanged(self) -> None:
        result = _run(
            [{"open": 100.0}, {"open": 101.0}],
            [
                _decision(
                    0,
                    "HOLD",
                    risk_levels={
                        "suggested_entry": None,
                        "stop_loss": None,
                        "take_profit": None,
                    },
                )
            ],
        )

        self.assertEqual(result["quote_cash"], 1_000.0)
        self.assertEqual(result["base_inventory"], {})
        self.assertEqual(result["fees_paid"], 0.0)
        self.assertEqual(result["marked_equity"], 1_000.0)
        self.assertEqual(len(result["equity_curve"]), 2)
        self.assertFalse(
            any(event["event_type"] == "SIMULATED_FILL" for event in result["events"])
        )

    def test_simulator_rejects_non_local_decision_provider_without_calling_it(self) -> None:
        class ExternalProvider:
            def decision_for(self, snapshot: dict[str, object]) -> dict[str, object]:
                raise AssertionError("A non-local provider must never be called.")

        broker = SimulatedSpotBroker(_config())
        with self.assertRaisesRegex(SimulationInputError, "local TimestampedDecisionProvider"):
            broker.run(_history([{"open": 100.0}]), ExternalProvider())

    def test_buy_fills_at_next_bar_open_not_at_decision_close(self) -> None:
        result = _run(
            [{"open": 100.0, "close": 100.0}, {"open": 110.0, "close": 110.0}],
            [_decision(0, "BUY")],
            _config(initial_capital=200.0),
        )

        buy = next(
            event
            for event in result["events"]
            if event["event_type"] == "SIMULATED_FILL"
            and event["reason"] == "BUY_SIGNAL"
        )
        self.assertEqual(buy["decision_timestamp"], "2025-01-01T01:00:00Z")
        self.assertEqual(buy["bar_open_timestamp"], "2025-01-01T01:00:00Z")
        self.assertEqual(buy["reference_price"], 110.0)
        self.assertAlmostEqual(result["base_inventory"][SYMBOL], 100.0 / 110.0)
        self.assertAlmostEqual(result["quote_cash"], 100.0)
        self.assertAlmostEqual(result["marked_equity"], 200.0)

    def test_fees_spread_and_slippage_use_explicit_adverse_fill_formula(self) -> None:
        result = _run(
            [{"open": 100.0}, {"open": 100.0}],
            [_decision(0, "BUY")],
            _config(
                initial_capital=2_000.0,
                quote_order_size=1_000.0,
                taker_fee_rate=0.001,
                spread_bps=20.0,
                slippage_bps=10.0,
            ),
        )

        expected_price = 100.0 * (1 + (20.0 / 2 + 10.0) / 10_000)
        expected_quantity = 1_000.0 / expected_price
        self.assertAlmostEqual(result["fees_paid"], 1.0)
        self.assertAlmostEqual(result["quote_cash"], 999.0)
        self.assertAlmostEqual(result["base_inventory"][SYMBOL], expected_quantity)
        self.assertAlmostEqual(result["open_positions"][SYMBOL]["entry_price"], expected_price)
        self.assertAlmostEqual(
            result["unrealized_pnl"],
            expected_quantity * 100.0 - 1_001.0,
        )
        self.assertAlmostEqual(
            result["marked_equity"],
            999.0 + expected_quantity * 100.0,
        )

    def test_participation_cap_partially_fills_and_cancels_signal_remainder(self) -> None:
        result = _run(
            [
                {"open": 100.0, "volume": 2.0},
                {"open": 100.0, "volume": 1_000.0},
            ],
            [_decision(0, "BUY")],
            _config(max_participation_fraction=0.1),
        )

        buy = next(
            event
            for event in result["events"]
            if event["event_type"] == "SIMULATED_FILL"
        )
        self.assertEqual(buy["status"], "PARTIAL")
        self.assertAlmostEqual(buy["filled_quantity"], 0.2)
        self.assertAlmostEqual(buy["unfilled_quantity"], 0.8)
        self.assertEqual(buy["remainder_action"], "cancelled")
        self.assertEqual(
            result["assumptions"]["participation_volume_reference"],
            "previous_completed_candle",
        )
        self.assertAlmostEqual(result["quote_cash"], 980.0)
        self.assertAlmostEqual(result["base_inventory"][SYMBOL], 0.2)

    def test_insufficient_cash_rejects_buy_and_sell_without_inventory_is_rejected(self) -> None:
        insufficient = _run(
            [{"open": 100.0}, {"open": 100.0}],
            [_decision(0, "BUY")],
            _config(
                initial_capital=100.0,
                quote_order_size=100.0,
                taker_fee_rate=0.01,
            ),
        )
        rejected_buy = next(
            event
            for event in insufficient["events"]
            if event["event_type"] == "SIMULATED_FILL"
        )
        self.assertEqual(rejected_buy["status"], "REJECTED")
        self.assertIn("Insufficient USDT cash", rejected_buy["detail"])
        self.assertEqual(insufficient["quote_cash"], 100.0)
        self.assertEqual(insufficient["base_inventory"], {})

        no_inventory = _run(
            [{"open": 100.0}, {"open": 100.0}],
            [_decision(0, "SELL")],
        )
        rejected_sell = next(
            event
            for event in no_inventory["events"]
            if event["event_type"] == "SIMULATED_FILL"
        )
        self.assertEqual(rejected_sell["status"], "REJECTED")
        self.assertIn("shorting is disabled", rejected_sell["detail"])
        self.assertEqual(no_inventory["base_inventory"], {})

    def test_sell_closes_only_existing_inventory(self) -> None:
        result = _run(
            [{"open": 100.0}, {"open": 100.0}, {"open": 120.0}],
            [_decision(0, "BUY"), _decision(1, "SELL")],
            _config(taker_fee_rate=0.01),
        )

        sells = [
            event
            for event in result["events"]
            if event["event_type"] == "SIMULATED_FILL"
            and event["reason"] == "SELL_SIGNAL"
        ]
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0]["status"], "FILLED")
        self.assertAlmostEqual(sells[0]["filled_quantity"], 1.0)
        self.assertEqual(result["base_inventory"], {})
        self.assertAlmostEqual(result["quote_cash"], 1_017.8)
        self.assertAlmostEqual(result["fees_paid"], 2.2)
        self.assertAlmostEqual(result["realized_pnl"], 17.8)

    def _run_protected_position(
        self, final_bar: dict[str, float]
    ) -> dict[str, object]:
        return _run(
            [
                {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0},
                {"open": 100.0, "high": 105.0, "low": 99.0, "close": 100.0},
                final_bar,
            ],
            [_decision(0, "BUY", risk_levels=_levels())],
            _config(initial_capital=200.0),
        )

    def test_stop_loss_and_take_profit_use_later_candle_ranges(self) -> None:
        stopped = self._run_protected_position(
            {"open": 100.0, "high": 105.0, "low": 94.0, "close": 100.0}
        )
        stop = next(
            event
            for event in stopped["events"]
            if event["event_type"] == "SIMULATED_FILL"
            and event["reason"] == "STOP_LOSS"
        )
        self.assertEqual(stop["reference_price"], 95.0)
        self.assertEqual(stop["fill_timing"], "intrabar_range")
        self.assertEqual(stopped["base_inventory"], {})
        self.assertAlmostEqual(stopped["quote_cash"], 195.0)
        self.assertAlmostEqual(stopped["realized_pnl"], -5.0)

        targeted = self._run_protected_position(
            {"open": 100.0, "high": 111.0, "low": 99.0, "close": 110.0}
        )
        target = next(
            event
            for event in targeted["events"]
            if event["event_type"] == "SIMULATED_FILL"
            and event["reason"] == "TAKE_PROFIT"
        )
        self.assertEqual(target["reference_price"], 110.0)
        self.assertEqual(target["fill_timing"], "intrabar_range")
        self.assertAlmostEqual(targeted["quote_cash"], 210.0)
        self.assertAlmostEqual(targeted["realized_pnl"], 10.0)

    def test_same_bar_stop_and_target_collision_uses_stop(self) -> None:
        result = self._run_protected_position(
            {"open": 100.0, "high": 111.0, "low": 94.0, "close": 100.0}
        )
        protective = [
            event
            for event in result["events"]
            if event["event_type"] == "SIMULATED_FILL"
        ]
        self.assertEqual([event["reason"] for event in protective], ["BUY_SIGNAL", "STOP_LOSS"])
        self.assertAlmostEqual(result["realized_pnl"], -5.0)
        self.assertEqual(result["base_inventory"], {})

    def test_gaps_use_worse_stop_open_and_never_improve_target_gap(self) -> None:
        stop_gap = self._run_protected_position(
            {"open": 90.0, "high": 93.0, "low": 85.0, "close": 90.0}
        )
        stop = next(
            event
            for event in stop_gap["events"]
            if event.get("reason") == "STOP_LOSS"
        )
        self.assertEqual(stop["reference_price"], 90.0)
        self.assertEqual(stop["fill_timing"], "bar_open_gap")
        self.assertEqual(stop_gap["quote_cash"], 190.0)

        target_gap = self._run_protected_position(
            {"open": 120.0, "high": 125.0, "low": 115.0, "close": 120.0}
        )
        target = next(
            event
            for event in target_gap["events"]
            if event.get("reason") == "TAKE_PROFIT"
        )
        self.assertEqual(target["reference_price"], 110.0)
        self.assertEqual(target["fill_timing"], "bar_open_gap")
        self.assertEqual(target_gap["quote_cash"], 210.0)

    def test_partial_protective_exit_respects_volume_and_remains_pending(self) -> None:
        result = _run(
            [
                {"open": 100.0},
                {"open": 100.0, "volume": 2.0},
                {"open": 100.0, "low": 94.0, "high": 105.0, "volume": 2.0},
                {"open": 90.0, "low": 85.0, "high": 93.0, "volume": 2.0},
            ],
            [_decision(0, "BUY", risk_levels=_levels())],
            _config(initial_capital=200.0, max_participation_fraction=0.1),
        )

        stop_fills = [
            event
            for event in result["events"]
            if event.get("reason") == "STOP_LOSS"
        ]
        self.assertEqual([event["status"] for event in stop_fills], ["PARTIAL", "PARTIAL"])
        self.assertEqual(
            [event["remainder_action"] for event in stop_fills],
            ["remains_pending", "remains_pending"],
        )
        self.assertAlmostEqual(result["base_inventory"][SYMBOL], 0.6)
        self.assertAlmostEqual(result["open_positions"][SYMBOL]["quantity"], 0.6)

    def test_final_candle_decision_is_not_executed_without_a_following_open(self) -> None:
        result = _run([{"open": 100.0}], [_decision(0, "BUY")])

        decision = next(
            event for event in result["events"] if event["event_type"] == "DECISION"
        )
        self.assertEqual(decision["outcome"], "NO_NEXT_CANDLE")
        self.assertFalse(
            any(event["event_type"] == "SIMULATED_FILL" for event in result["events"])
        )
        self.assertEqual(result["quote_cash"], 1_000.0)

    def test_simulation_is_reproducible(self) -> None:
        bars = [
            {"open": 100.0},
            {"open": 101.0},
            {"open": 102.0, "high": 111.0, "low": 99.0, "close": 105.0},
        ]
        decisions = [_decision(0, "BUY", risk_levels=_levels())]

        first = _run(bars, decisions)
        second = _run(bars, decisions)

        self.assertEqual(first, second)
        self.assertTrue(
            all(
                math.isfinite(value)
                for value in (
                    first["quote_cash"],
                    first["fees_paid"],
                    first["realized_pnl"],
                    first["unrealized_pnl"],
                    first["marked_equity"],
                )
            )
        )


if __name__ == "__main__":
    unittest.main()
