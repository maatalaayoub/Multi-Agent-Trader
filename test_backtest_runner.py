"""Offline tests for the historical backtest command-line runner."""

import builtins
import csv
import importlib
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from unit_test_support import isolate_test_environment

isolate_test_environment()

from backtest.data import HistoricalOHLCV, load_ohlcv_csv
from backtest.replay import replay_market_snapshots


class OfflineBacktestRunnerTests(unittest.TestCase):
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

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.candles_path = self.root / "synthetic-candles.csv"
        self.decisions_path = self.root / "synthetic-decisions.json"
        self._write_candles()
        self._write_decisions(self._complete_decisions())
        self.runner, self.blocked_imports = self._import_runner_offline()

    def _write_candles(self) -> None:
        self.candles_path.write_text(
            "symbol,timeframe,timestamp,open,high,low,close,volume\n"
            "BTC/USDT,1h,2025-01-01T00:00:00Z,100,102,99,101,100\n"
            "BTC/USDT,1h,2025-01-01T01:00:00Z,101,104,100,103,100\n"
            "BTC/USDT,1h,2025-01-01T02:00:00Z,103,105,102,104,100\n",
            encoding="utf-8",
        )

    def _complete_decisions(self) -> list[dict[str, object]]:
        return [
            {
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "decision_timestamp": "2025-01-01T01:00:00Z",
                "signal": "BUY",
            },
            {
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "decision_timestamp": "2025-01-01T02:00:00Z",
                "signal": "SELL",
            },
            {
                "symbol": "BTC/USDT",
                "timeframe": "1h",
                "decision_timestamp": "2025-01-01T03:00:00Z",
                "signal": "HOLD",
            },
        ]

    def _write_decisions(self, records: list[dict[str, object]]) -> None:
        self.decisions_path.write_text(
            json.dumps(records),
            encoding="utf-8",
        )

    def _write_trending_candles(self, path: Path) -> None:
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        prices = [100.0] * 60
        prices.extend(100.0 + 3.0 * index for index in range(1, 31))
        lines = [
            "symbol,timeframe,timestamp,open,high,low,close,volume"
        ]
        for index, close in enumerate(prices):
            open_price = close
            lines.append(
                "BTC/USDT,1h,"
                f"{(start + timedelta(hours=index)).isoformat().replace('+00:00', 'Z')},"
                f"{open_price},{close + 2.0},{close - 2.0},{close},1000"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _write_evaluation_end_inventory_candles(self, path: Path) -> None:
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)
        lines = ["symbol,timeframe,timestamp,open,high,low,close,volume"]
        for index in range(62):
            if index < 60:
                open_price, high, low, close = 100.0, 100.5, 99.5, 100.0
            elif index == 60:
                open_price, high, low, close = 100.0, 103.2, 99.8, 103.0
            else:
                open_price, high, low, close = 103.0, 103.1, 102.8, 102.95
            timestamp = (
                start + timedelta(hours=index)
            ).isoformat().replace("+00:00", "Z")
            lines.append(
                f"BTC/USDT,1h,{timestamp},{open_price},{high},{low},{close},1000"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _evaluation_arguments(
        self,
        candles_path: Path,
        start: str,
        end: str,
        output_path: Path,
    ) -> list[str]:
        return [
            "--candles",
            str(candles_path),
            "--baseline",
            "deterministic-technical",
            "--initial-capital",
            "1000",
            "--quote-order-size",
            "100",
            "--evaluation-start",
            start,
            "--evaluation-end",
            end,
            "--output",
            str(output_path),
        ]

    @staticmethod
    def _import_runner_offline():
        blocked = []
        forbidden_roots = {
            "agents",
            "autopilot",
            "ccxt",
            "config",
            "dashboard_app",
            "requests",
        }
        real_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            root = name.split(".", 1)[0]
            if root in forbidden_roots:
                blocked.append(name)
                raise AssertionError(f"Forbidden module import: {name}")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded_import):
            module = importlib.import_module("backtest.run")
        return module, blocked

    def _invoke(self, arguments: list[str]) -> tuple[int, str, str]:
        stdout = StringIO()
        stderr = StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = self.runner.main(arguments)
        return code, stdout.getvalue(), stderr.getvalue()

    def _arguments(self, output_path: Path, *extra: str) -> list[str]:
        return [
            "--candles",
            str(self.candles_path),
            "--decisions",
            str(self.decisions_path),
            "--initial-capital",
            "1000",
            "--quote-order-size",
            "100",
            "--output",
            str(output_path),
            *extra,
        ]

    def test_successful_report_generation_is_offline_and_includes_context(self) -> None:
        output_path = self.root / "report.json"
        original_candles = self.candles_path.read_bytes()
        original_decisions = self.decisions_path.read_bytes()
        code, stdout, stderr = self._invoke(self._arguments(output_path))

        self.assertEqual(code, 0, stderr)
        self.assertIn("Offline report written", stdout)
        self.assertEqual(self.blocked_imports, [])
        self.assertEqual(self.candles_path.read_bytes(), original_candles)
        self.assertEqual(self.decisions_path.read_bytes(), original_decisions)

        markdown_path = output_path.with_suffix(".md")
        self.assertTrue(output_path.is_file())
        self.assertTrue(markdown_path.is_file())
        report = json.loads(output_path.read_text(encoding="utf-8"))
        runner_metadata = report["metadata"]["runner"]
        self.assertEqual(
            runner_metadata["input_files"],
            {
                "candles": self.candles_path.name,
                "decisions": self.decisions_path.name,
            },
        )
        self.assertEqual(runner_metadata["decision_coverage"]["missing_records"], 0)
        diagnostics = runner_metadata["execution_diagnostics"]
        self.assertEqual(diagnostics["decision_events"]["total"], 3)
        self.assertEqual(
            diagnostics["decision_events"]["by_signal"],
            {"BUY": 1, "SELL": 1, "HOLD": 1},
        )
        self.assertEqual(
            diagnostics["simulated_orders"]["by_status"]["FILLED"],
            2,
        )
        self.assertEqual(
            diagnostics["simulated_orders"]["by_status"]["PARTIAL"],
            0,
        )
        self.assertEqual(
            diagnostics["simulated_orders"]["by_status"]["REJECTED"],
            0,
        )
        self.assertIn("does not test the current LLM strategy", report["warnings"][0])
        self.assertIn("do not establish future profitability", report["warnings"][1])
        markdown = markdown_path.read_text(encoding="utf-8")
        self.assertIn("Run inputs and decision provenance", markdown)
        self.assertIn("synthetic-decisions.json", markdown)
        self.assertIn("Open positions: none", markdown)
        self.assertIn("does not test the current LLM strategy", markdown)

    def test_csv_decisions_are_accepted(self) -> None:
        csv_path = self.root / "synthetic-decisions.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(
                output,
                fieldnames=(
                    "symbol",
                    "timeframe",
                    "decision_timestamp",
                    "signal",
                    "confidence",
                ),
            )
            writer.writeheader()
            for record in self._complete_decisions():
                writer.writerow({**record, "confidence": 80})

        output_path = self.root / "csv-report.json"
        arguments = self._arguments(output_path)
        decision_index = arguments.index("--decisions") + 1
        arguments[decision_index] = str(csv_path)
        code, _, stderr = self._invoke(arguments)

        self.assertEqual(code, 0, stderr)
        report = json.loads(output_path.read_text(encoding="utf-8"))
        self.assertEqual(
            report["metadata"]["runner"]["input_files"]["decisions"],
            csv_path.name,
        )

    def test_deterministic_baseline_is_separate_and_prominently_labeled(self) -> None:
        output_path = self.root / "baseline-report.json"
        arguments = [
            "--candles",
            str(self.candles_path),
            "--baseline",
            "deterministic-technical",
            "--initial-capital",
            "1000",
            "--quote-order-size",
            "100",
            "--output",
            str(output_path),
        ]
        code, _, stderr = self._invoke(arguments)

        self.assertEqual(code, 0, stderr)
        report = json.loads(output_path.read_text(encoding="utf-8"))
        runner_metadata = report["metadata"]["runner"]
        self.assertEqual(
            runner_metadata["decision_provider"],
            "deterministic_baseline",
        )
        self.assertEqual(
            runner_metadata["decision_coverage"]["generated_records"],
            3,
        )
        self.assertEqual(runner_metadata["decision_coverage"]["supplied_records"], 0)
        self.assertIn("entry_rule", runner_metadata["baseline"])
        self.assertEqual(
            runner_metadata["execution_diagnostics"]["decision_events"]["total"],
            3,
        )
        self.assertEqual(
            runner_metadata["execution_diagnostics"]["simulated_orders"]["total"],
            0,
        )
        self.assertIn(
            "Decision and execution diagnostics",
            output_path.with_suffix(".md").read_text(encoding="utf-8"),
        )
        self.assertIn("not the current LLM analyst", report["warnings"][0])
        markdown = output_path.with_suffix(".md").read_text(encoding="utf-8")
        self.assertIn("Decision provider: deterministic technical benchmark", markdown)
        self.assertIn("EMA_20 crosses", markdown)
        self.assertIn("not the current LLM analyst", markdown)

    def test_baseline_validation_does_not_require_decision_file_or_simulate(self) -> None:
        arguments = [
            "--candles",
            str(self.candles_path),
            "--baseline",
            "deterministic-technical",
            "--initial-capital",
            "1000",
            "--quote-order-size",
            "100",
            "--validate-only",
        ]
        with patch.object(
            self.runner.SimulatedSpotBroker,
            "run",
            side_effect=AssertionError("Validation mode must not simulate."),
        ):
            code, stdout, stderr = self._invoke(arguments)

        self.assertEqual(code, 0, stderr)
        self.assertIn(
            "online deterministic-technical provider for 3 replay timestamps",
            stdout,
        )
        self.assertFalse((self.root / "report.json").exists())

    def test_chronological_evaluation_excludes_warmup_and_uses_causal_boundary(self) -> None:
        candles_path = self.root / "trend.csv"
        self._write_trending_candles(candles_path)
        history = load_ohlcv_csv(candles_path)
        snapshots = list(replay_market_snapshots(history))
        bullish_cross = next(
            index
            for index in range(1, len(snapshots))
            if snapshots[index - 1]["ready"]
            and snapshots[index]["ready"]
            and snapshots[index - 1]["indicators"]["EMA_20"]
            <= snapshots[index - 1]["indicators"]["EMA_50"]
            and snapshots[index]["indicators"]["EMA_20"]
            > snapshots[index]["indicators"]["EMA_50"]
        )
        end_index = bullish_cross + 5
        start = snapshots[bullish_cross]["decision_timestamp"]
        end = snapshots[end_index]["decision_timestamp"]

        altered_candles = history.candles.copy()
        altered_candles.loc[end_index + 1 :, ["open", "high", "low", "close"]] = [
            180.0,
            182.0,
            178.0,
            180.0,
        ]
        altered_history = HistoricalOHLCV(
            symbol=history.symbol,
            timeframe=history.timeframe,
            candles=altered_candles,
            gaps=(),
        )
        altered_snapshots = list(replay_market_snapshots(altered_history))
        self.assertEqual(
            snapshots[bullish_cross]["indicators"],
            altered_snapshots[bullish_cross]["indicators"],
        )
        self.assertEqual(
            snapshots[bullish_cross]["last_close_price"],
            altered_snapshots[bullish_cross]["last_close_price"],
        )

        output_path = self.root / "chronological-evaluation.json"
        captured: dict[str, object] = {}
        original_run = self.runner.SimulatedSpotBroker.run

        def capture_run(broker, simulation_data, provider):
            result = original_run(broker, simulation_data, provider)
            captured["simulation_data"] = simulation_data
            captured["result"] = result
            return result

        with patch.object(
            self.runner.SimulatedSpotBroker,
            "run",
            new=capture_run,
        ):
            code, _, stderr = self._invoke(
                self._evaluation_arguments(
                    candles_path,
                    start,
                    end,
                    output_path,
                )
            )

        self.assertEqual(code, 0, stderr)
        simulation_result = captured["result"]
        simulation_data = captured["simulation_data"]
        self.assertEqual(
            len(simulation_data.candles),
            end_index + 1,
        )
        decision_events = [
            event
            for event in simulation_result["events"]
            if event["event_type"] == "DECISION"
        ]
        order_events = [
            event
            for event in simulation_result["events"]
            if event["event_type"] == "SIMULATED_FILL"
        ]
        self.assertTrue(decision_events)
        self.assertEqual(decision_events[0]["decision_timestamp"], start)
        self.assertTrue(all(event["decision_timestamp"] >= start for event in decision_events))
        self.assertTrue(
            all(
                event["bar_open_timestamp"]
                in {
                    snapshot["candle_open_timestamp"]
                    for snapshot in snapshots[bullish_cross : end_index + 1]
                }
                for event in order_events
            )
        )
        self.assertGreaterEqual(
            sum(event["signal"] == "BUY" for event in decision_events),
            1,
        )

        report = json.loads(output_path.read_text(encoding="utf-8"))
        evaluation = report["metadata"]["runner"]["evaluation"]
        scored_count = end_index - bullish_cross + 1
        self.assertEqual(evaluation["evaluation_start_utc"], start)
        self.assertEqual(evaluation["evaluation_end_utc"], end)
        self.assertEqual(evaluation["scored_candle_count"], scored_count)
        self.assertEqual(
            evaluation["warmup"]["candle_count"],
            bullish_cross,
        )
        self.assertEqual(
            evaluation["warmup"]["end_candle_close_utc"],
            snapshots[bullish_cross - 1]["decision_timestamp"],
        )
        self.assertEqual(
            report["metadata"]["data_period"]["candle_count"],
            scored_count,
        )
        self.assertEqual(
            report["metadata"]["data_period"]["start_candle_open"],
            snapshots[bullish_cross]["candle_open_timestamp"],
        )
        self.assertEqual(
            report["metadata"]["runner"]["execution_diagnostics"][
                "decision_events"
            ]["total"],
            scored_count,
        )
        self.assertAlmostEqual(
            report["metrics"]["total_fees_quote"],
            sum(event["fee_quote"] for event in order_events),
        )
        self.assertAlmostEqual(
            report["metrics"]["turnover_quote"],
            sum(event["gross_quote"] for event in order_events),
        )
        markdown = output_path.with_suffix(".md").read_text(encoding="utf-8")
        self.assertIn("Chronological out-of-sample evaluation", markdown)
        self.assertIn(start, markdown)
        self.assertIn(end, markdown)
        self.assertIn("indicator context only", markdown)

    def test_evaluation_end_is_final_scored_mark_with_open_inventory_valuation(self) -> None:
        candles_path = self.root / "evaluation-end-inventory.csv"
        self._write_evaluation_end_inventory_candles(candles_path)
        history = load_ohlcv_csv(candles_path)
        snapshots = list(replay_market_snapshots(history))
        start_index = 60
        end_index = 61
        previous = snapshots[start_index - 1]
        boundary = snapshots[start_index]
        self.assertTrue(previous["ready"])
        self.assertTrue(boundary["ready"])
        self.assertLessEqual(
            previous["indicators"]["EMA_20"],
            previous["indicators"]["EMA_50"],
        )
        self.assertGreater(
            boundary["indicators"]["EMA_20"],
            boundary["indicators"]["EMA_50"],
        )
        start = boundary["decision_timestamp"]
        end = snapshots[end_index]["decision_timestamp"]

        output_path = self.root / "evaluation-end-inventory.json"
        captured: dict[str, object] = {}
        original_run = self.runner.SimulatedSpotBroker.run
        original_build_report = self.runner.build_performance_report

        def capture_run(broker, simulation_data, provider):
            result = original_run(broker, simulation_data, provider)
            captured["raw_result"] = result
            return result

        def capture_build_report(simulation_result, scored_data):
            captured["scored_result"] = simulation_result
            captured["scored_data"] = scored_data
            return original_build_report(simulation_result, scored_data)

        with (
            patch.object(
                self.runner.SimulatedSpotBroker,
                "run",
                new=capture_run,
            ),
            patch.object(
                self.runner,
                "build_performance_report",
                new=capture_build_report,
            ),
        ):
            code, _, stderr = self._invoke(
                self._evaluation_arguments(
                    candles_path,
                    start,
                    end,
                    output_path,
                )
            )

        self.assertEqual(code, 0, stderr)
        raw_result = captured["raw_result"]
        scored_result = captured["scored_result"]
        scored_data = captured["scored_data"]
        scored_curve = scored_result["equity_curve"]
        scored_timestamps = [
            point["decision_timestamp"] for point in scored_curve
        ]
        self.assertEqual(scored_timestamps, [start, end])
        self.assertEqual(len(scored_data.candles), 2)
        self.assertEqual(
            scored_data.candles.iloc[-1]["close"],
            history.candles.iloc[end_index]["close"],
        )

        warmup_marks = [
            point
            for point in raw_result["equity_curve"]
            if point["decision_timestamp"] < start
        ]
        self.assertEqual(len(warmup_marks), start_index)
        for point in warmup_marks:
            self.assertEqual(point["fees_paid"], 0.0)
            self.assertEqual(point["quote_cash"], 1000.0)
            self.assertEqual(point["base_inventory"], {})
            self.assertEqual(point["marked_equity"], 1000.0)

        warmup_events = [
            event
            for event in raw_result["events"]
            if (
                event["event_type"] == "DECISION"
                and event["decision_timestamp"] < start
            )
            or (
                event["event_type"] == "SIMULATED_FILL"
                and event["bar_open_timestamp"]
                < snapshots[start_index]["candle_open_timestamp"]
            )
        ]
        self.assertEqual(warmup_events, [])
        decisions = [
            event
            for event in raw_result["events"]
            if event["event_type"] == "DECISION"
        ]
        self.assertEqual(decisions[0]["decision_timestamp"], start)
        self.assertEqual(decisions[0]["signal"], "BUY")
        fills = [
            event
            for event in raw_result["events"]
            if event["event_type"] == "SIMULATED_FILL"
            and event["reason"] == "BUY_SIGNAL"
        ]
        self.assertEqual(len(fills), 1)
        self.assertEqual(
            fills[0]["bar_open_timestamp"],
            snapshots[start_index + 1]["candle_open_timestamp"],
        )

        report = json.loads(output_path.read_text(encoding="utf-8"))
        final_point = scored_curve[-1]
        ending_state = report["ending_state"]
        final_quantity = ending_state["base_inventory"]["BTC/USDT"]
        self.assertGreater(final_quantity, 0.0)
        self.assertEqual(final_point["decision_timestamp"], end)
        self.assertEqual(
            final_point["mark_price"],
            history.candles.iloc[end_index]["close"],
        )
        self.assertAlmostEqual(
            final_point["base_inventory"]["BTC/USDT"],
            final_quantity,
        )
        self.assertEqual(
            report["metadata"]["data_period"]["end_candle_close"],
            end,
        )
        expected_equity = (
            ending_state["quote_cash"]
            + final_quantity * history.candles.iloc[end_index]["close"]
        )
        self.assertAlmostEqual(final_point["marked_equity"], expected_equity)
        self.assertAlmostEqual(
            ending_state["final_marked_equity"],
            final_point["marked_equity"],
        )
        metrics = report["metrics"]
        self.assertAlmostEqual(
            metrics["final_equity_quote"],
            final_point["marked_equity"],
        )
        self.assertAlmostEqual(
            metrics["net_return_pct"],
            (expected_equity / 1000.0 - 1.0) * 100.0,
        )
        equity_samples = [
            1000.0,
            *(point["marked_equity"] for point in scored_curve),
        ]
        peak = equity_samples[0]
        expected_max_drawdown = 0.0
        for equity in equity_samples[1:]:
            expected_max_drawdown = min(
                expected_max_drawdown,
                (equity / peak - 1.0) * 100.0,
            )
            peak = max(peak, equity)
        self.assertLess(expected_max_drawdown, 0.0)
        self.assertAlmostEqual(
            metrics["max_drawdown_pct"],
            expected_max_drawdown,
        )
        self.assertAlmostEqual(
            metrics["total_fees_quote"],
            sum(event["fee_quote"] for event in fills),
        )

    def test_evaluation_ranges_fail_closed_for_invalid_reversed_short_and_unwarmed_dates(self) -> None:
        candles_path = self.root / "trend-validation.csv"
        self._write_trending_candles(candles_path)
        history = load_ohlcv_csv(candles_path)
        snapshots = list(replay_market_snapshots(history))
        ready_index = next(
            index
            for index in range(1, len(snapshots))
            if snapshots[index - 1]["ready"] and snapshots[index]["ready"]
        )
        valid_start = snapshots[ready_index]["decision_timestamp"]
        valid_end = snapshots[ready_index + 2]["decision_timestamp"]
        early_start = snapshots[3]["decision_timestamp"]
        early_end = snapshots[5]["decision_timestamp"]
        cases = (
            ("not-a-timestamp", valid_end, "ISO-8601"),
            (
                "2025-01-03T00:00:00+01:00",
                valid_end,
                "explicit UTC timezone",
            ),
            (valid_end, valid_start, "not be later"),
            (valid_start, valid_start, "at least two scored candles"),
            (early_start, early_end, "Insufficient indicator warm-up"),
        )
        for index, (start, end, message) in enumerate(cases):
            with self.subTest(message=message):
                output_path = self.root / f"invalid-evaluation-{index}.json"
                code, _, stderr = self._invoke(
                    self._evaluation_arguments(
                        candles_path,
                        start,
                        end,
                        output_path,
                    )
                    + ["--validate-only"]
                )
                self.assertEqual(code, 2)
                self.assertIn(message, stderr)
                self.assertFalse(output_path.exists())

    def test_evaluation_options_require_both_boundaries_and_baseline_mode(self) -> None:
        output_path = self.root / "invalid-mode.json"
        baseline_args = [
            "--candles",
            str(self.candles_path),
            "--baseline",
            "deterministic-technical",
            "--initial-capital",
            "1000",
            "--quote-order-size",
            "100",
            "--evaluation-start",
            "2025-01-01T01:00:00Z",
            "--validate-only",
        ]
        code, _, stderr = self._invoke(baseline_args)
        self.assertEqual(code, 2)
        self.assertIn("must be provided together", stderr)

        decision_args = self._arguments(output_path) + [
            "--evaluation-start",
            "2025-01-01T01:00:00Z",
            "--evaluation-end",
            "2025-01-01T03:00:00Z",
            "--validate-only",
        ]
        code, _, stderr = self._invoke(decision_args)
        self.assertEqual(code, 2)
        self.assertIn("supported only with --baseline", stderr)

    def test_missing_decisions_are_reported_as_fail_closed_holds(self) -> None:
        self._write_decisions([])
        output_path = self.root / "missing.json"
        code, _, stderr = self._invoke(self._arguments(output_path))

        self.assertEqual(code, 0, stderr)
        report = json.loads(output_path.read_text(encoding="utf-8"))
        coverage = report["metadata"]["runner"]["decision_coverage"]
        self.assertEqual(coverage["matched_records"], 0)
        self.assertEqual(coverage["missing_records"], 3)
        self.assertTrue(any("treated as HOLD" in warning for warning in report["warnings"]))
        self.assertEqual(report["metrics"]["trade_count"], 0)
        self.assertEqual(report["ending_state"]["base_inventory"], {})

    def test_invalid_decision_timestamp_and_schema_fail_before_output(self) -> None:
        output_path = self.root / "invalid.json"
        invalid_timestamp = self._complete_decisions()
        invalid_timestamp[0]["decision_timestamp"] = "2025-01-01T01:00:00"
        self._write_decisions(invalid_timestamp)
        code, _, stderr = self._invoke(self._arguments(output_path))
        self.assertEqual(code, 2)
        self.assertIn("explicit timezone", stderr)
        self.assertFalse(output_path.exists())

        invalid_schema = self._complete_decisions()
        invalid_schema[0]["unapproved"] = "BUY"
        self._write_decisions(invalid_schema)
        code, _, stderr = self._invoke(self._arguments(output_path))
        self.assertEqual(code, 2)
        self.assertIn("unsupported fields", stderr)
        self.assertFalse(output_path.exists())

        non_utc_timestamp = self._complete_decisions()
        non_utc_timestamp[0]["decision_timestamp"] = "2025-01-01T02:00:00+01:00"
        self._write_decisions(non_utc_timestamp)
        code, _, stderr = self._invoke(self._arguments(output_path))
        self.assertEqual(code, 2)
        self.assertIn("must be UTC close timestamps", stderr)
        self.assertFalse(output_path.exists())

    def test_output_cannot_overwrite_inputs_or_existing_reports_by_default(self) -> None:
        original_decisions = self.decisions_path.read_bytes()
        code, _, stderr = self._invoke(
            self._arguments(self.decisions_path, "--overwrite")
        )
        self.assertEqual(code, 2)
        self.assertIn("must not overwrite an input", stderr)
        self.assertEqual(self.decisions_path.read_bytes(), original_decisions)

        existing_path = self.root / "existing.json"
        existing_path.write_text("keep", encoding="utf-8")
        code, _, stderr = self._invoke(self._arguments(existing_path))
        self.assertEqual(code, 2)
        self.assertIn("pass --overwrite", stderr)
        self.assertEqual(existing_path.read_text(encoding="utf-8"), "keep")

        code, _, stderr = self._invoke(
            self._arguments(existing_path, "--overwrite")
        )
        self.assertEqual(code, 0, stderr)
        self.assertIsInstance(
            json.loads(existing_path.read_text(encoding="utf-8")),
            dict,
        )

    def test_validate_only_checks_inputs_without_simulation_or_reports(self) -> None:
        output_path = self.root / "not-written.json"
        with patch.object(
            self.runner.SimulatedSpotBroker,
            "run",
            side_effect=AssertionError("Validation mode must not simulate."),
        ):
            code, stdout, stderr = self._invoke(
                self._arguments(output_path, "--validate-only")
            )

        self.assertEqual(code, 0, stderr)
        self.assertIn("Validation OK", stdout)
        self.assertFalse(output_path.exists())
        self.assertFalse(output_path.with_suffix(".md").exists())

    def test_help_is_available(self) -> None:
        with redirect_stdout(StringIO()):
            with self.assertRaises(SystemExit) as exit_info:
                self.runner.main(["--help"])
        self.assertEqual(exit_info.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
