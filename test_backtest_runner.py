"""Offline tests for the historical backtest command-line runner."""

import builtins
import csv
import importlib
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from unit_test_support import isolate_test_environment

isolate_test_environment()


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
