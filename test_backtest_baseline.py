"""Offline tests for the fixed deterministic technical benchmark."""

import socket
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd

from unit_test_support import isolate_test_environment

isolate_test_environment()

from backtest.baselines import (
    BASELINE_METADATA,
    generate_baseline_decisions,
)
from backtest.data import HistoricalOHLCV
from backtest.decisions import TimestampedDecisionProvider
from backtest.metrics import (
    build_performance_report,
    render_performance_report_markdown,
)
from backtest.replay import replay_market_snapshots
from backtest.simulator import SimulatedSpotBroker, SpotSimulationConfig


SYMBOL = "BTC/USDT"
TIMEFRAME = "1h"
START = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _history(prices: list[float]) -> HistoricalOHLCV:
    rows = []
    for index, close in enumerate(prices):
        rows.append(
            {
                "symbol": SYMBOL,
                "timeframe": TIMEFRAME,
                "timestamp": START + timedelta(hours=index),
                "open": close,
                "high": close + 1.0,
                "low": close - 1.0,
                "close": close,
                "volume": 100_000.0,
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


def _trend_history() -> HistoricalOHLCV:
    prices = [100.0] * 50
    prices.extend(100.0 + 2.0 * step for step in range(1, 31))
    prices.extend(160.0 - 2.0 * step for step in range(1, 41))
    return _history(prices)


class DeterministicTechnicalBaselineTests(unittest.TestCase):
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

    def test_exact_crossovers_emit_buy_then_sell_only_while_logically_long(self) -> None:
        snapshots = list(replay_market_snapshots(_trend_history()))
        decisions = generate_baseline_decisions(snapshots)
        signals = [
            (index, decision["signal"])
            for index, decision in enumerate(decisions)
            if decision["signal"] != "HOLD"
        ]

        self.assertEqual([signal for _, signal in signals], ["BUY", "SELL"])
        buy_index, _ = signals[0]
        sell_index, _ = signals[1]
        self.assertGreater(buy_index, 0)
        self.assertGreater(sell_index, buy_index)

        prior = snapshots[buy_index - 1]["indicators"]
        current = snapshots[buy_index]["indicators"]
        self.assertLessEqual(prior["EMA_20"], prior["EMA_50"])
        self.assertGreater(current["EMA_20"], current["EMA_50"])
        prior = snapshots[sell_index - 1]["indicators"]
        current = snapshots[sell_index]["indicators"]
        self.assertGreaterEqual(prior["EMA_20"], prior["EMA_50"])
        self.assertLess(current["EMA_20"], current["EMA_50"])

        risk = decisions[buy_index]["risk_levels"]
        self.assertLess(
            risk["stop_loss"],
            risk["suggested_entry"],
        )
        self.assertLess(
            risk["suggested_entry"],
            risk["take_profit"],
        )

    def test_warmup_and_invalid_indicators_fail_closed_to_hold(self) -> None:
        short_snapshots = list(replay_market_snapshots(_history([100.0] * 49)))
        self.assertTrue(
            all(
                item["signal"] == "HOLD"
                for item in generate_baseline_decisions(short_snapshots)
            )
        )

        snapshots = list(replay_market_snapshots(_trend_history()))
        crossing_index = next(
            index
            for index in range(1, len(snapshots))
            if snapshots[index - 1]["ready"]
            and snapshots[index]["indicators"]["EMA_20"]
            > snapshots[index]["indicators"]["EMA_50"]
            and snapshots[index - 1]["indicators"]["EMA_20"]
            <= snapshots[index - 1]["indicators"]["EMA_50"]
        )
        invalid = [dict(snapshot) for snapshot in snapshots[: crossing_index + 1]]
        invalid[-1] = {
            **invalid[-1],
            "indicators": {**invalid[-1]["indicators"], "ATR_14": None},
        }
        decisions = generate_baseline_decisions(invalid)
        self.assertEqual(decisions[-1]["signal"], "HOLD")

    def test_timestamps_match_snapshots_and_output_is_deterministic(self) -> None:
        snapshots = list(replay_market_snapshots(_trend_history()))

        first = generate_baseline_decisions(snapshots)
        second = generate_baseline_decisions(snapshots)

        self.assertEqual(first, second)
        self.assertEqual(
            [decision["decision_timestamp"] for decision in first],
            [snapshot["decision_timestamp"] for snapshot in snapshots],
        )

    def test_future_candles_cannot_change_prior_decisions(self) -> None:
        history = _trend_history()
        full_snapshots = list(replay_market_snapshots(history))
        prefix_length = 65
        prefix = HistoricalOHLCV(
            symbol=history.symbol,
            timeframe=history.timeframe,
            candles=history.candles.iloc[:prefix_length].copy(),
            gaps=(),
        )
        prefix_decisions = generate_baseline_decisions(
            list(replay_market_snapshots(prefix))
        )
        full_decisions = generate_baseline_decisions(full_snapshots)

        self.assertEqual(prefix_decisions, full_decisions[:prefix_length])

        changed = history.candles.copy()
        changed.loc[prefix_length:, "close"] = 75.0
        changed.loc[prefix_length:, "open"] = 75.0
        changed.loc[prefix_length:, "high"] = 76.0
        changed.loc[prefix_length:, "low"] = 74.0
        altered = HistoricalOHLCV(
            symbol=history.symbol,
            timeframe=history.timeframe,
            candles=changed,
            gaps=(),
        )
        altered_decisions = generate_baseline_decisions(
            list(replay_market_snapshots(altered))
        )
        self.assertEqual(
            full_decisions[:prefix_length],
            altered_decisions[:prefix_length],
        )

    def test_generated_decisions_run_through_simulator_and_metrics(self) -> None:
        history = _trend_history()
        snapshots = list(replay_market_snapshots(history))
        decisions = generate_baseline_decisions(snapshots)
        provider = TimestampedDecisionProvider(
            decisions,
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
        )
        result = SimulatedSpotBroker(
            SpotSimulationConfig(
                initial_capital=1_000.0,
                quote_order_size=100.0,
                taker_fee_rate=0.0,
                spread_bps=0.0,
                slippage_bps=0.0,
                max_participation_fraction=1.0,
            )
        ).run(history, provider)
        report = build_performance_report(result, history)
        markdown = render_performance_report_markdown(
            {
                **report,
                "metadata": {
                    **report["metadata"],
                    "runner": {
                        "decision_provider": "deterministic_baseline",
                        "input_files": {"candles": "synthetic.csv"},
                        "decision_coverage": {
                            "matched_records": len(decisions),
                            "replay_timestamps": len(decisions),
                            "missing_records": 0,
                        },
                        "baseline": BASELINE_METADATA,
                    },
                },
                "warnings": [
                    "Deterministic benchmark only; not the current LLM analyst."
                ],
            }
        )

        fill_events = [
            event
            for event in result["events"]
            if event["event_type"] == "SIMULATED_FILL"
        ]
        self.assertTrue(
            any(event["reason"] == "BUY_SIGNAL" for event in fill_events)
        )
        self.assertTrue(
            any(event["reason"] == "SELL_SIGNAL" for event in fill_events)
        )
        self.assertTrue(all(value >= 0 for value in result["base_inventory"].values()))
        self.assertEqual(report["metadata"]["symbol"], SYMBOL)
        self.assertIn("deterministic technical benchmark", markdown)
        self.assertIn("not the current LLM analyst", markdown)
        self.assertEqual(report["metrics"]["trade_count"], 1)


if __name__ == "__main__":
    unittest.main()
