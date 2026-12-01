"""Offline broker-interaction tests for the deterministic technical baseline."""

import socket
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd

from unit_test_support import isolate_test_environment

isolate_test_environment()

from backtest.baselines import (
    BASELINE_METADATA,
    DeterministicTechnicalBaselineProvider,
)
from backtest.data import HistoricalOHLCV
from backtest.metrics import build_performance_report, render_performance_report_markdown
from backtest.replay import replay_market_snapshots
from backtest.simulator import SimulatedSpotBroker, SpotSimulationConfig


SYMBOL = "BTC/USDT"
TIMEFRAME = "1h"
START = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _history(
    prices: list[float],
    *,
    volumes: list[float] | None = None,
    range_size: float = 10.0,
) -> HistoricalOHLCV:
    if volumes is None:
        volumes = [100_000.0] * len(prices)
    rows = []
    for index, (close, volume) in enumerate(zip(prices, volumes)):
        rows.append(
            {
                "symbol": SYMBOL,
                "timeframe": TIMEFRAME,
                "timestamp": START + timedelta(hours=index),
                "open": close,
                "high": close + range_size,
                "low": close - range_size,
                "close": close,
                "volume": volume,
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


def _trend_prices() -> list[float]:
    prices = [100.0] * 50
    prices.extend(100.0 + 2.0 * step for step in range(1, 31))
    prices.extend(160.0 - 2.0 * step for step in range(1, 41))
    return prices


def _reversal_prices() -> list[float]:
    prices = [100.0] * 50
    prices.extend(100.0 + 2.0 * step for step in range(1, 31))
    prices.extend(160.0 - step for step in range(1, 36))
    prices.extend(125.0 + step for step in range(1, 41))
    return prices


def _cross_indices(
    history: HistoricalOHLCV,
) -> tuple[int, int, int | None]:
    snapshots = list(replay_market_snapshots(history))
    crosses_up = []
    crosses_down = []
    previous_up_index = None
    for index in range(1, len(snapshots)):
        previous = snapshots[index - 1]["indicators"]
        current = snapshots[index]["indicators"]
        if not snapshots[index - 1]["ready"] or not snapshots[index]["ready"]:
            continue
        if (
            previous["EMA_20"] <= previous["EMA_50"]
            and current["EMA_20"] > current["EMA_50"]
        ):
            crosses_up.append(index)
        if previous["EMA_20"] >= previous["EMA_50"] and (
            current["EMA_20"] < current["EMA_50"]
        ):
            crosses_down.append(index)
    first_up = crosses_up[0]
    first_down = next(index for index in crosses_down if index > first_up)
    later_up = next(
        (index for index in crosses_up if index > first_down),
        None,
    )
    return first_up, first_down, later_up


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
    history: HistoricalOHLCV,
    config: SpotSimulationConfig | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    provider = DeterministicTechnicalBaselineProvider(
        symbol=SYMBOL,
        timeframe=TIMEFRAME,
    )
    result = SimulatedSpotBroker(config or _config()).run(history, provider)
    return result, build_performance_report(result, history)


def _synthetic_snapshots(
    history: HistoricalOHLCV,
    ema_pairs: list[tuple[float, float]],
) -> list[dict[str, object]]:
    snapshots = list(replay_market_snapshots(history))
    if len(snapshots) != len(ema_pairs):
        raise AssertionError("Synthetic EMA values must align with replay snapshots.")
    for snapshot, (ema_20, ema_50) in zip(snapshots, ema_pairs):
        indicators = dict(snapshot["indicators"])
        indicators.update(
            {
                "EMA_20": ema_20,
                "EMA_50": ema_50,
                "ATR_14": 1.0,
            }
        )
        snapshot["ready"] = True
        snapshot["indicators"] = indicators
    return snapshots


def _run_with_snapshots(
    history: HistoricalOHLCV,
    snapshots: list[dict[str, object]],
    config: SpotSimulationConfig,
) -> dict[str, object]:
    provider = DeterministicTechnicalBaselineProvider(
        symbol=SYMBOL,
        timeframe=TIMEFRAME,
    )
    with patch(
        "backtest.simulator.replay_market_snapshots",
        return_value=snapshots,
    ):
        return SimulatedSpotBroker(config).run(history, provider)


def _decision_events(result: dict[str, object]) -> list[dict[str, object]]:
    return [
        event
        for event in result["events"]
        if event["event_type"] == "DECISION"
    ]


def _fill_events(
    result: dict[str, object],
    *,
    reason: str | None = None,
) -> list[dict[str, object]]:
    return [
        event
        for event in result["events"]
        if event["event_type"] == "SIMULATED_FILL"
        and (reason is None or event["reason"] == reason)
    ]


def _with_candles(
    history: HistoricalOHLCV,
    candles: pd.DataFrame,
) -> HistoricalOHLCV:
    return HistoricalOHLCV(
        symbol=history.symbol,
        timeframe=history.timeframe,
        candles=candles,
        gaps=(),
    )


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

    def test_exact_crossovers_emit_buy_then_sell_while_inventory_is_open(self) -> None:
        history = _history(_trend_prices())
        result, report = _run(history)
        decisions = _decision_events(result)
        signals = [event["signal"] for event in decisions if event["signal"] != "HOLD"]

        self.assertEqual(signals, ["BUY", "SELL"])
        self.assertTrue(any(event["reason"] == "BUY_SIGNAL" for event in _fill_events(result)))
        self.assertTrue(any(event["reason"] == "SELL_SIGNAL" for event in _fill_events(result)))
        self.assertEqual(result["base_inventory"], {})
        self.assertEqual(report["metrics"]["trade_count"], 1)

    def test_invalid_values_and_warmup_hold(self) -> None:
        history = _history([100.0] * 49)
        result, _ = _run(history)
        self.assertTrue(
            all(event["signal"] == "HOLD" for event in _decision_events(result))
        )

        provider = DeterministicTechnicalBaselineProvider(
            symbol=SYMBOL,
            timeframe=TIMEFRAME,
        )
        previous = {
            "symbol": SYMBOL,
            "timeframe": TIMEFRAME,
            "decision_timestamp": "2025-01-01T00:00:00Z",
            "ready": True,
            "last_close_price": 100.0,
            "indicators": {"EMA_20": 99.0, "EMA_50": 100.0, "ATR_14": 1.0},
        }
        current = {
            **previous,
            "decision_timestamp": "2025-01-01T01:00:00Z",
            "indicators": {"EMA_20": 101.0, "EMA_50": 100.0, "ATR_14": None},
        }
        broker_state = {
            "base_inventory": 0.0,
            "protective_exit_pending": False,
            "protective_exit_closed_this_bar": False,
        }
        provider.decision_for(previous, broker_state)
        self.assertEqual(provider.decision_for(current, broker_state)["signal"], "HOLD")

    def test_timestamp_alignment_and_deterministic_runs(self) -> None:
        history = _history(_trend_prices())
        first, _ = _run(history)
        second, _ = _run(history)
        snapshots = list(replay_market_snapshots(history))

        self.assertEqual(first, second)
        self.assertEqual(
            [event["decision_timestamp"] for event in _decision_events(first)],
            [snapshot["decision_timestamp"] for snapshot in snapshots],
        )

    def test_rejected_buy_does_not_create_phantom_position_or_later_sell(self) -> None:
        history = _history(_trend_prices())
        result, report = _run(
            history,
            _config(
                initial_capital=100.0,
                quote_order_size=100.0,
                taker_fee_rate=0.01,
            ),
        )

        rejected_buys = [
            event
            for event in _fill_events(result, reason="BUY_SIGNAL")
            if event["status"] == "REJECTED"
        ]
        self.assertEqual(len(rejected_buys), 1)
        self.assertIn("Insufficient USDT cash", rejected_buys[0]["detail"])
        self.assertFalse(
            any(event["signal"] == "SELL" for event in _decision_events(result))
        )
        self.assertEqual(result["base_inventory"], {})
        self.assertEqual(report["metrics"]["trade_count"], 0)
        self.assertEqual(report["metrics"]["open_trade_count"], 0)

    def test_rejected_buy_then_explicit_bearish_cross_stays_flat(self) -> None:
        history = _history([100.0] * 4, range_size=1.0)
        snapshots = _synthetic_snapshots(
            history,
            [
                (99.0, 100.0),
                (101.0, 100.0),
                (99.0, 100.0),
                (98.0, 100.0),
            ],
        )

        self.assertLessEqual(
            snapshots[0]["indicators"]["EMA_20"],
            snapshots[0]["indicators"]["EMA_50"],
        )
        self.assertGreater(
            snapshots[1]["indicators"]["EMA_20"],
            snapshots[1]["indicators"]["EMA_50"],
        )
        self.assertGreaterEqual(
            snapshots[1]["indicators"]["EMA_20"],
            snapshots[1]["indicators"]["EMA_50"],
        )
        self.assertLess(
            snapshots[2]["indicators"]["EMA_20"],
            snapshots[2]["indicators"]["EMA_50"],
        )

        result = _run_with_snapshots(
            history,
            snapshots,
            _config(
                initial_capital=100.0,
                quote_order_size=100.0,
                taker_fee_rate=0.01,
            ),
        )
        decisions = _decision_events(result)
        rejected_buys = _fill_events(result, reason="BUY_SIGNAL")

        self.assertEqual(decisions[1]["signal"], "BUY")
        self.assertEqual(decisions[1]["outcome"], "QUEUED_NEXT_OPEN")
        self.assertEqual(len(rejected_buys), 1)
        self.assertEqual(rejected_buys[0]["status"], "REJECTED")
        self.assertEqual(
            rejected_buys[0]["decision_timestamp"],
            snapshots[1]["decision_timestamp"],
        )
        self.assertEqual(
            rejected_buys[0]["bar_open_timestamp"],
            snapshots[2]["candle_open_timestamp"],
        )
        self.assertEqual(rejected_buys[0]["base_inventory_after"], 0.0)
        self.assertEqual(decisions[2]["signal"], "HOLD")
        self.assertEqual(result["base_inventory"], {})
        self.assertEqual(result["quote_cash"], 100.0)
        self.assertFalse(any(event["signal"] == "SELL" for event in decisions))

    def test_partial_buy_is_sold_using_actual_inventory(self) -> None:
        prices = _trend_prices()
        history = _history(prices)
        buy_index, _, _ = _cross_indices(history)
        volumes = [100_000.0] * len(prices)
        volumes[buy_index] = 1.0
        history = _history(prices, volumes=volumes)

        result, report = _run(
            history,
            _config(max_participation_fraction=0.1),
        )
        buys = _fill_events(result, reason="BUY_SIGNAL")
        sells = _fill_events(result, reason="SELL_SIGNAL")

        self.assertEqual(buys[0]["status"], "PARTIAL")
        self.assertEqual(buys[0]["remainder_action"], "cancelled")
        self.assertEqual(sells[-1]["status"], "FILLED")
        self.assertEqual(result["base_inventory"], {})
        self.assertEqual(report["metrics"]["trade_count"], 1)

    def test_protective_full_exit_prevents_stale_sell_and_same_bar_reentry(self) -> None:
        history = _history(_trend_prices())
        buy_index, _, _ = _cross_indices(history)
        snapshots = list(replay_market_snapshots(history))
        stop = (
            snapshots[buy_index]["last_close_price"]
            - 2 * snapshots[buy_index]["indicators"]["ATR_14"]
        )
        candles = history.candles.copy()
        candles.loc[buy_index + 1, "low"] = min(
            candles.loc[buy_index + 1, "low"],
            stop - 1.0,
        )
        history = _with_candles(history, candles)

        result, report = _run(history)
        protective = _fill_events(result, reason="STOP_LOSS")
        self.assertTrue(any(event["status"] == "FILLED" for event in protective))
        self.assertFalse(
            any(event["signal"] == "SELL" for event in _decision_events(result))
        )
        self.assertEqual(result["base_inventory"], {})
        self.assertEqual(report["metrics"]["trade_count"], 1)

    def test_protective_close_blocks_bullish_cross_buy_until_later_close(self) -> None:
        history = _history([100.0] * 7, range_size=1.0)
        candles = history.candles.copy()
        candles.loc[3, ["open", "high", "low", "close"]] = [
            97.0,
            100.0,
            96.0,
            99.0,
        ]
        history = _with_candles(history, candles)
        snapshots = _synthetic_snapshots(
            history,
            [
                (99.0, 100.0),
                (101.0, 100.0),
                (99.0, 100.0),
                (101.0, 100.0),
                (99.0, 100.0),
                (101.0, 100.0),
                (102.0, 100.0),
            ],
        )

        self.assertLessEqual(
            snapshots[0]["indicators"]["EMA_20"],
            snapshots[0]["indicators"]["EMA_50"],
        )
        self.assertGreater(
            snapshots[1]["indicators"]["EMA_20"],
            snapshots[1]["indicators"]["EMA_50"],
        )
        self.assertLess(
            snapshots[2]["indicators"]["EMA_20"],
            snapshots[2]["indicators"]["EMA_50"],
        )
        self.assertLessEqual(
            snapshots[2]["indicators"]["EMA_20"],
            snapshots[2]["indicators"]["EMA_50"],
        )
        self.assertGreater(
            snapshots[3]["indicators"]["EMA_20"],
            snapshots[3]["indicators"]["EMA_50"],
        )

        result = _run_with_snapshots(history, snapshots, _config())
        decisions = _decision_events(result)
        stop_exits = _fill_events(result, reason="STOP_LOSS")
        rejected_sells = [
            event
            for event in _fill_events(result, reason="SELL_SIGNAL")
            if event["status"] == "REJECTED"
        ]
        buy_fills = _fill_events(result, reason="BUY_SIGNAL")

        self.assertEqual(len(stop_exits), 1)
        self.assertEqual(stop_exits[0]["status"], "FILLED")
        self.assertEqual(stop_exits[0]["base_inventory_after"], 0.0)
        self.assertEqual(
            stop_exits[0]["bar_open_timestamp"],
            snapshots[3]["candle_open_timestamp"],
        )
        self.assertEqual(len(rejected_sells), 1)
        self.assertEqual(rejected_sells[0]["base_inventory_after"], 0.0)
        self.assertEqual(decisions[3]["signal"], "HOLD")
        self.assertEqual(decisions[3]["outcome"], "HOLD")
        self.assertFalse(
            any(
                event["reason"] == "BUY_SIGNAL"
                and event["bar_open_timestamp"]
                == snapshots[3]["candle_open_timestamp"]
                for event in buy_fills
            )
        )

        self.assertEqual(decisions[5]["signal"], "BUY")
        self.assertEqual(decisions[5]["outcome"], "QUEUED_NEXT_OPEN")
        later_buy = next(
            event
            for event in buy_fills
            if event["decision_timestamp"] == snapshots[5]["decision_timestamp"]
        )
        self.assertEqual(later_buy["status"], "FILLED")
        self.assertEqual(
            later_buy["bar_open_timestamp"],
            snapshots[6]["candle_open_timestamp"],
        )
        self.assertEqual(result["base_inventory"][SYMBOL], later_buy["filled_quantity"])

    def test_partial_protective_exit_holds_until_broker_clears_pending_state(self) -> None:
        prices = _trend_prices()
        history = _history(prices)
        buy_index, _, _ = _cross_indices(history)
        snapshots = list(replay_market_snapshots(history))
        next_open = history.candles.iloc[buy_index + 1]["open"]
        requested_quantity = 100.0 / next_open
        participation = 0.1
        volumes = [100_000.0] * len(prices)
        volumes[buy_index] = requested_quantity * 1.5 / participation
        history = _history(prices, volumes=volumes)
        stop = (
            snapshots[buy_index]["last_close_price"]
            - 2 * snapshots[buy_index]["indicators"]["ATR_14"]
        )
        candles = history.candles.copy()
        candles.loc[buy_index + 1, "low"] = min(
            candles.loc[buy_index + 1, "low"],
            stop - 1.0,
        )
        history = _with_candles(history, candles)

        result, _ = _run(
            history,
            _config(max_participation_fraction=participation),
        )
        protective = _fill_events(result, reason="STOP_LOSS")
        decisions = _decision_events(result)

        self.assertEqual(protective[0]["status"], "PARTIAL")
        self.assertGreater(protective[0]["base_inventory_after"], 0.0)
        self.assertEqual(decisions[buy_index + 1]["signal"], "HOLD")
        self.assertEqual(protective[-1]["status"], "FILLED")
        self.assertFalse(_fill_events(result, reason="SELL_SIGNAL"))
        self.assertEqual(result["base_inventory"], {})

    def _partial_sell_reversal_run(
        self,
    ) -> tuple[dict[str, object], int, int]:
        prices = _reversal_prices()
        history = _history(prices)
        _, sell_cross, later_buy_cross = _cross_indices(history)
        self.assertIsNotNone(later_buy_cross)
        volumes = [100_000.0] * len(prices)
        for index in range(sell_cross, later_buy_cross + 1):
            volumes[index] = 0.1
        history = _history(prices, volumes=volumes)
        result, _ = _run(
            history,
            _config(max_participation_fraction=0.1),
        )
        return result, sell_cross, later_buy_cross

    def test_partial_sell_retries_while_actual_inventory_remains(self) -> None:
        result, sell_cross, later_up_cross = self._partial_sell_reversal_run()
        sell_fills = _fill_events(result, reason="SELL_SIGNAL")
        decisions = _decision_events(result)

        self.assertGreater(len(sell_fills), 1)
        self.assertEqual(sell_fills[0]["status"], "PARTIAL")
        self.assertEqual(decisions[sell_cross]["signal"], "SELL")
        self.assertEqual(decisions[later_up_cross]["signal"], "SELL")
        self.assertTrue(
            any(
                point["decision_timestamp"]
                == decisions[later_up_cross]["decision_timestamp"]
                and point["base_inventory"].get(SYMBOL, 0.0) > 0.0
                for point in result["equity_curve"]
            )
        )

    def test_no_buy_is_emitted_while_residual_inventory_remains(self) -> None:
        result, sell_cross, later_up_cross = self._partial_sell_reversal_run()
        decisions = _decision_events(result)
        self.assertGreater(later_up_cross, sell_cross)
        self.assertEqual(decisions[later_up_cross]["signal"], "SELL")
        self.assertFalse(
            any(
                event["signal"] == "BUY"
                for event in decisions[sell_cross : later_up_cross + 1]
            )
        )

    def test_future_candles_do_not_change_prior_online_decisions(self) -> None:
        history = _history(_reversal_prices())
        snapshots = list(replay_market_snapshots(history))
        prefix_length = 70
        prefix = _with_candles(
            history,
            history.candles.iloc[:prefix_length].copy(),
        )
        full_result, _ = _run(history)
        prefix_result, _ = _run(prefix)
        full_decisions = _decision_events(full_result)
        prefix_decisions = _decision_events(prefix_result)

        self.assertEqual(
            prefix_decisions[:-1],
            full_decisions[: prefix_length - 1],
        )

        altered_candles = history.candles.copy()
        altered_candles.loc[prefix_length:, "open"] = 120.0
        altered_candles.loc[prefix_length:, "close"] = 120.0
        altered_candles.loc[prefix_length:, "high"] = 130.0
        altered_candles.loc[prefix_length:, "low"] = 110.0
        altered = _with_candles(history, altered_candles)
        altered_result, _ = _run(altered)
        altered_decisions = _decision_events(altered_result)
        self.assertEqual(
            full_decisions[: prefix_length - 1],
            altered_decisions[: prefix_length - 1],
        )

    def test_online_baseline_report_labels_provider_and_rules(self) -> None:
        result, report = _run(_history(_trend_prices()))
        report["metadata"]["runner"] = {
            "decision_provider": "deterministic_baseline",
            "input_files": {"candles": "synthetic.csv"},
            "decision_coverage": {
                "generated_records": len(_decision_events(result)),
                "matched_records": len(_decision_events(result)),
                "replay_timestamps": len(_decision_events(result)),
                "missing_records": 0,
            },
            "baseline": BASELINE_METADATA,
        }
        report["warnings"] = ["Not the current LLM analyst."]
        markdown = render_performance_report_markdown(report)
        self.assertIn("Decision provider: deterministic technical benchmark", markdown)
        self.assertIn("inventory is positive", markdown)


if __name__ == "__main__":
    unittest.main()
