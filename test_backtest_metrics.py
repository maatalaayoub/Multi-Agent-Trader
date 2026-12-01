"""Offline tests for deterministic simulator metrics and baselines."""

import json
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from unit_test_support import isolate_test_environment

isolate_test_environment()

from backtest import (
    HistoricalOHLCV,
    MetricsInputError,
    build_performance_report,
    render_performance_report_markdown,
    write_performance_report,
)
from backtest.metrics import _completed_trade_pnls


SYMBOL = "BTC/USDT"
TIMEFRAME = "1h"
START = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _history(count: int = 6) -> HistoricalOHLCV:
    bar_values = [
        (100.0, 100.0, 100.0),
        (100.0, 120.0, 100.0),
        (110.0, 90.0, 90.0),
        (100.0, 100.0, 100.0),
        (100.0, 100.0, 100.0),
        (90.0, 90.0, 90.0),
    ][:count]
    rows = []
    for index, (open_price, close_price, low) in enumerate(bar_values):
        high = max(open_price, close_price, low)
        rows.append(
            {
                "symbol": SYMBOL,
                "timeframe": TIMEFRAME,
                "timestamp": START + timedelta(hours=index),
                "open": open_price,
                "high": high,
                "low": low,
                "close": close_price,
                "volume": 100.0,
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


def _point(
    hour: int,
    *,
    mark: float,
    cash: float,
    inventory: float,
    equity: float,
    fees: float,
    realized: float,
    unrealized: float,
) -> dict[str, object]:
    return {
        "decision_timestamp": (START + timedelta(hours=hour)).isoformat().replace(
            "+00:00", "Z"
        ),
        "mark_price": mark,
        "quote_cash": cash,
        "base_inventory": {SYMBOL: inventory} if inventory > 0 else {},
        "fees_paid": fees,
        "realized_pnl": realized,
        "unrealized_pnl": unrealized,
        "marked_equity": equity,
    }


def _fill(
    reason: str,
    *,
    hour: int,
    quantity: float,
    gross: float,
    fee: float,
    inventory_after: float,
    status: str = "FILLED",
) -> dict[str, object]:
    return {
        "event_type": "SIMULATED_FILL",
        "reason": reason,
        "status": status,
        "symbol": SYMBOL,
        "decision_timestamp": (START + timedelta(hours=hour)).isoformat().replace(
            "+00:00", "Z"
        ),
        "bar_open_timestamp": (START + timedelta(hours=hour)).isoformat().replace(
            "+00:00", "Z"
        ),
        "filled_quantity": quantity,
        "gross_quote": gross,
        "fee_quote": fee,
        "base_inventory_after": inventory_after,
    }


def _simulator_result(history: HistoricalOHLCV | None = None) -> dict[str, object]:
    count = len(history.candles) if history is not None else 6
    curve = [
        _point(
            1,
            mark=100,
            cash=1_000,
            inventory=0,
            equity=1_000,
            fees=0,
            realized=0,
            unrealized=0,
        ),
        _point(
            2,
            mark=120,
            cash=495,
            inventory=5,
            equity=1_095,
            fees=5,
            realized=0,
            unrealized=95,
        ),
        _point(
            3,
            mark=90,
            cash=712.8,
            inventory=3,
            equity=982.8,
            fees=7.2,
            realized=15.8,
            unrealized=-33,
        ),
        _point(
            4,
            mark=100,
            cash=1_009.8,
            inventory=0,
            equity=1_009.8,
            fees=10.2,
            realized=9.8,
            unrealized=0,
        ),
        _point(
            5,
            mark=100,
            cash=807.8,
            inventory=2,
            equity=1_007.8,
            fees=12.2,
            realized=9.8,
            unrealized=-2,
        ),
        _point(
            6,
            mark=90,
            cash=986,
            inventory=0,
            equity=986,
            fees=14,
            realized=-14,
            unrealized=0,
        ),
    ][:count]
    final = curve[-1]
    events = [
        _fill(
            "BUY_SIGNAL",
            hour=1,
            quantity=5,
            gross=500,
            fee=5,
            inventory_after=5,
        ),
        _fill(
            "SELL_SIGNAL",
            hour=2,
            quantity=2,
            gross=220,
            fee=2.2,
            inventory_after=3,
            status="PARTIAL",
        ),
        _fill(
            "SELL_SIGNAL",
            hour=3,
            quantity=3,
            gross=300,
            fee=3,
            inventory_after=0,
        ),
        _fill(
            "BUY_SIGNAL",
            hour=4,
            quantity=2,
            gross=200,
            fee=2,
            inventory_after=2,
        ),
        _fill(
            "SELL_SIGNAL",
            hour=5,
            quantity=2,
            gross=180,
            fee=1.8,
            inventory_after=0,
        ),
    ]
    return {
        "symbol": SYMBOL,
        "timeframe": TIMEFRAME,
        "base_currency": "BTC",
        "quote_currency": "USDT",
        "initial_capital": 1_000.0,
        "final_mark_price": final["mark_price"],
        "assumptions": {
            "quote_order_size": 100.0,
            "taker_fee_rate": 0.01,
            "spread_bps": 0.0,
            "slippage_bps": 0.0,
            "max_participation_fraction": 0.1,
            "signal_fill_timing": "next_candle_open",
            "participation_volume_reference": "previous_completed_candle",
        },
        "quote_cash": final["quote_cash"],
        "base_inventory": final["base_inventory"],
        "open_positions": {},
        "fees_paid": 14.0 if count == 6 else 0.0,
        "realized_pnl": -14.0 if count == 6 else 0.0,
        "unrealized_pnl": final["unrealized_pnl"],
        "marked_equity": final["marked_equity"],
        "total_pnl": final["marked_equity"] - 1_000.0,
        "equity_curve": curve,
        "events": events if count == 6 else [],
    }


class PerformanceMetricsTests(unittest.TestCase):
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

    def test_returns_drawdown_turnover_fees_and_trade_statistics(self) -> None:
        history = _history()
        history.candles.loc[0, ["open", "high"]] = [130.0, 130.0]
        history.candles.loc[0, "volume"] = 2.0
        history.candles.loc[1, "volume"] = 1_000.0
        report = build_performance_report(_simulator_result(history), history)
        metrics = report["metrics"]

        self.assertAlmostEqual(metrics["initial_equity_quote"], 1_000.0)
        self.assertAlmostEqual(metrics["final_equity_quote"], 986.0)
        self.assertAlmostEqual(metrics["net_return_pct"], -1.4)
        self.assertAlmostEqual(metrics["gross_return_before_fees_pct"], 0.0)
        self.assertAlmostEqual(metrics["max_drawdown_pct"], (982.8 / 1_095 - 1) * 100)
        self.assertEqual(metrics["max_drawdown_peak_timestamp"], "2025-01-01T02:00:00Z")
        self.assertEqual(metrics["max_drawdown_trough_timestamp"], "2025-01-01T03:00:00Z")
        self.assertIsNone(metrics["max_drawdown_recovery_timestamp"])
        self.assertFalse(metrics["max_drawdown_recovered"])
        self.assertEqual(metrics["max_drawdown_duration_periods"], 4)
        self.assertAlmostEqual(metrics["turnover_quote"], 1_400.0)
        self.assertAlmostEqual(metrics["turnover_ratio"], 1.4)
        self.assertAlmostEqual(metrics["total_fees_quote"], 14.0)
        self.assertEqual(metrics["trade_count"], 2)
        self.assertAlmostEqual(metrics["win_rate_pct"], 50.0)
        self.assertAlmostEqual(metrics["average_win_quote"], 9.8)
        self.assertAlmostEqual(metrics["average_loss_quote"], -23.8)
        self.assertAlmostEqual(metrics["profit_factor"], 9.8 / 23.8)
        self.assertTrue(math.isfinite(metrics["annualized_volatility_pct"]))
        self.assertTrue(math.isfinite(metrics["sharpe_ratio"]))
        self.assertTrue(math.isfinite(metrics["sortino_ratio"]))

    def test_cash_and_buy_and_hold_baselines_are_aligned_and_costed(self) -> None:
        history = _history()
        history.candles.loc[0, "volume"] = 2.0
        history.candles.loc[1, "volume"] = 1_000.0
        report = build_performance_report(_simulator_result(history), history)
        baselines = report["baselines"]
        cash = baselines["no_trade_cash"]["metrics"]
        buy_hold = baselines["buy_and_hold_spot"]["metrics"]

        self.assertEqual(
            baselines["no_trade_cash"]["label"],
            "No-trade cash baseline (not a strategy result)",
        )
        self.assertAlmostEqual(cash["initial_equity_quote"], 1_000.0)
        self.assertAlmostEqual(cash["final_equity_quote"], 1_000.0)
        self.assertAlmostEqual(cash["net_return_pct"], 0.0)
        self.assertAlmostEqual(cash["turnover_quote"], 0.0)
        self.assertEqual(cash["average_exposure_pct"], 0.0)
        self.assertIsNone(cash["sharpe_ratio"])
        self.assertIn("zero", cash["unavailable_reasons"]["sharpe_ratio"])

        self.assertIn("not a strategy result", baselines["buy_and_hold_spot"]["label"])
        expected_quantity = 2.0 * 0.1
        expected_gross = expected_quantity * 100.0
        expected_fee = expected_gross * 0.01
        expected_final_equity = 1_000.0 - expected_gross - expected_fee + expected_quantity * 90.0
        self.assertAlmostEqual(buy_hold["total_fees_quote"], expected_fee)
        self.assertAlmostEqual(
            buy_hold["final_equity_quote"], expected_final_equity
        )
        self.assertAlmostEqual(
            baselines["buy_and_hold_spot"]["ending_inventory"][SYMBOL],
            expected_quantity,
        )
        self.assertIn(
            "second candle",
            baselines["buy_and_hold_spot"]["assumptions"]["entry"],
        )
        self.assertIn(
            "preceding completed candle",
            report["metadata"]["fill_assumptions"]["participation_volume_reference"],
        )

    def test_insufficient_samples_and_undefined_trade_metrics_are_explained(self) -> None:
        history = _history(1)
        result = _simulator_result(history)
        report = build_performance_report(result, history)
        metrics = report["metrics"]

        self.assertIsNone(metrics["annualized_volatility_pct"])
        self.assertIsNone(metrics["sharpe_ratio"])
        self.assertIsNone(metrics["sortino_ratio"])
        self.assertIn(
            "At least two",
            metrics["unavailable_reasons"]["annualized_volatility_pct"],
        )
        self.assertEqual(metrics["trade_count"], 0)
        self.assertIsNone(metrics["win_rate_pct"])
        self.assertIsNone(metrics["average_win_quote"])
        self.assertIsNone(metrics["average_loss_quote"])
        self.assertIsNone(metrics["profit_factor"])
        self.assertIn("No completed trades", metrics["unavailable_reasons"]["win_rate_pct"])
        self.assertEqual(
            report["baselines"]["buy_and_hold_spot"]["ending_inventory"], {}
        )

    def test_tiny_positive_residual_remains_open_but_exact_zero_completes_trade(self) -> None:
        sold_quantity = 1.0 - 5e-13
        residual = 1.0 - sold_quantity
        buy = _fill(
            "BUY_SIGNAL",
            hour=1,
            quantity=1.0,
            gross=100.0,
            fee=0.0,
            inventory_after=1.0,
        )
        partial_sell = _fill(
            "SELL_SIGNAL",
            hour=2,
            quantity=sold_quantity,
            gross=sold_quantity * 100.0,
            fee=0.0,
            inventory_after=residual,
            status="PARTIAL",
        )
        completed, open_count = _completed_trade_pnls([buy, partial_sell], SYMBOL)
        self.assertEqual(completed, [])
        self.assertEqual(open_count, 1)

        full_sell = _fill(
            "SELL_SIGNAL",
            hour=2,
            quantity=1.0,
            gross=100.0,
            fee=0.0,
            inventory_after=0.0,
        )
        completed, open_count = _completed_trade_pnls([buy, full_sell], SYMBOL)
        self.assertEqual(completed, [0.0])
        self.assertEqual(open_count, 0)

    def test_profit_factor_is_zero_when_completed_trades_only_lose(self) -> None:
        history = _history(3)
        history.candles.loc[2, ["open", "high", "low", "close"]] = [
            90.0,
            120.0,
            90.0,
            120.0,
        ]
        result = {
            "symbol": SYMBOL,
            "timeframe": TIMEFRAME,
            "base_currency": "BTC",
            "quote_currency": "USDT",
            "initial_capital": 1_000.0,
            "final_mark_price": 120.0,
            "assumptions": {
                "quote_order_size": 100.0,
                "taker_fee_rate": 0.01,
                "spread_bps": 0.0,
                "slippage_bps": 0.0,
                "max_participation_fraction": 0.1,
                "signal_fill_timing": "next_candle_open",
                "participation_volume_reference": "previous_completed_candle",
            },
            "quote_cash": 976.2,
            "base_inventory": {},
            "open_positions": {},
            "fees_paid": 3.8,
            "realized_pnl": -23.8,
            "unrealized_pnl": 0.0,
            "marked_equity": 976.2,
            "equity_curve": [
                _point(
                    1,
                    mark=100,
                    cash=1_000,
                    inventory=0,
                    equity=1_000,
                    fees=0,
                    realized=0,
                    unrealized=0,
                ),
                _point(
                    2,
                    mark=120,
                    cash=798,
                    inventory=2,
                    equity=1_038,
                    fees=2,
                    realized=0,
                    unrealized=-2,
                ),
                _point(
                    3,
                    mark=120,
                    cash=976.2,
                    inventory=0,
                    equity=976.2,
                    fees=3.8,
                    realized=-23.8,
                    unrealized=0,
                ),
            ],
            "events": [
                _fill(
                    "BUY_SIGNAL",
                    hour=1,
                    quantity=2,
                    gross=200,
                    fee=2,
                    inventory_after=2,
                ),
                _fill(
                    "SELL_SIGNAL",
                    hour=2,
                    quantity=2,
                    gross=180,
                    fee=1.8,
                    inventory_after=0,
                ),
            ],
        }
        metrics = build_performance_report(result, history)["metrics"]

        self.assertEqual(metrics["trade_count"], 1)
        self.assertAlmostEqual(metrics["average_loss_quote"], -23.8)
        self.assertEqual(metrics["profit_factor"], 0.0)

    def test_report_contains_period_assumptions_notice_and_is_reproducible(self) -> None:
        report = build_performance_report(_simulator_result(), _history())
        markdown = render_performance_report_markdown(report)

        self.assertEqual(report["metadata"]["data_period"]["candle_count"], 6)
        self.assertEqual(
            report["metadata"]["data_period"]["start_candle_open"],
            "2025-01-01T00:00:00Z",
        )
        self.assertEqual(
            report["metadata"]["data_period"]["end_candle_close"],
            "2025-01-01T06:00:00Z",
        )
        self.assertIn("does not establish", report["notice"])
        self.assertIn("not a strategy result", markdown)
        self.assertIn("OHLCV simulation only", markdown)
        self.assertIn("preceding completed candle", markdown)

        with tempfile.TemporaryDirectory() as temp_dir:
            json_path = Path(temp_dir) / "report.json"
            markdown_path = Path(temp_dir) / "report.md"
            write_performance_report(report, json_path, markdown_path)
            first_json = json_path.read_text(encoding="utf-8")
            first_markdown = markdown_path.read_text(encoding="utf-8")
            write_performance_report(report, json_path, markdown_path)
            self.assertEqual(json_path.read_text(encoding="utf-8"), first_json)
            self.assertEqual(markdown_path.read_text(encoding="utf-8"), first_markdown)
            self.assertEqual(json.loads(first_json), report)

    def test_curve_alignment_and_fee_reconciliation_are_required(self) -> None:
        history = _history()
        mismatched_curve = _simulator_result()
        mismatched_curve["equity_curve"] = list(mismatched_curve["equity_curve"])
        mismatched_curve["equity_curve"][0] = dict(
            mismatched_curve["equity_curve"][0],
            decision_timestamp="2025-01-01T00:30:00Z",
        )
        with self.assertRaisesRegex(MetricsInputError, "does not align"):
            build_performance_report(mismatched_curve, history)

        mismatched_fees = _simulator_result()
        mismatched_fees["fees_paid"] = 13.0
        with self.assertRaisesRegex(MetricsInputError, "does not reconcile"):
            build_performance_report(mismatched_fees, history)

        mismatched_curve_fees = _simulator_result()
        mismatched_curve_fees["equity_curve"] = list(
            mismatched_curve_fees["equity_curve"]
        )
        mismatched_curve_fees["equity_curve"][-1] = dict(
            mismatched_curve_fees["equity_curve"][-1],
            fees_paid=13.0,
        )
        with self.assertRaisesRegex(MetricsInputError, "Final equity-curve fees"):
            build_performance_report(mismatched_curve_fees, history)

        mismatched_curve_fees = _simulator_result()
        mismatched_curve_fees["equity_curve"] = list(
            mismatched_curve_fees["equity_curve"]
        )
        mismatched_curve_fees["equity_curve"][-1] = dict(
            mismatched_curve_fees["equity_curve"][-1],
            fees_paid=13.0,
        )
        with self.assertRaisesRegex(MetricsInputError, "Final equity-curve fees"):
            build_performance_report(mismatched_curve_fees, history)


if __name__ == "__main__":
    unittest.main()
