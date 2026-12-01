"""Offline command-line runner for local historical Spot simulations."""

import argparse
import csv
import json
import os
import sys
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .baselines import (
    BASELINE_ID,
    BASELINE_METADATA,
    BaselineInputError,
    DeterministicTechnicalBaselineProvider,
)
from .data import HistoricalDataError, HistoricalOHLCV, load_ohlcv_csv
from .decisions import DecisionValidationError, TimestampedDecisionProvider
from .metrics import (
    MetricsInputError,
    build_performance_report,
    write_performance_report,
)
from .replay import ReplayInputError, replay_market_snapshots
from .simulator import (
    SimulatedSpotBroker,
    SimulationInputError,
    SpotSimulationConfig,
)


_REQUIRED_DECISION_COLUMNS = {
    "symbol",
    "timeframe",
    "decision_timestamp",
    "signal",
}
_OPTIONAL_DECISION_COLUMNS = {"confidence", "risk_levels"}
class RunnerInputError(ValueError):
    """Raised when CLI paths or decision files are invalid."""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run an offline historical simulation using local candles and "
            "either user-supplied decisions or a deterministic benchmark."
        )
    )
    parser.add_argument("--candles", required=True, help="Local validated OHLCV CSV.")
    decision_source = parser.add_mutually_exclusive_group(required=True)
    decision_source.add_argument(
        "--decisions",
        help="Local timestamped decision JSON array or CSV file.",
    )
    decision_source.add_argument(
        "--baseline",
        choices=(BASELINE_ID,),
        help=(
            "Use the fixed deterministic technical benchmark "
            "(not the current LLM analyst)."
        ),
    )
    parser.add_argument(
        "--initial-capital",
        required=True,
        type=float,
        help="Explicit starting quote cash.",
    )
    parser.add_argument(
        "--quote-order-size",
        required=True,
        type=float,
        help="Explicit quote notional for each BUY signal.",
    )
    parser.add_argument(
        "--evaluation-start",
        help=(
            "Optional inclusive UTC candle-close boundary for chronological "
            "baseline evaluation; requires --evaluation-end."
        ),
    )
    parser.add_argument(
        "--evaluation-end",
        help=(
            "Optional inclusive UTC candle-close boundary; requires "
            "--evaluation-start."
        ),
    )
    parser.add_argument(
        "--output",
        help="Output JSON report path; a sibling Markdown report is also written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing existing report outputs (never input files).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate local inputs and configuration without simulating or writing reports.",
    )
    args = parser.parse_args(argv)

    try:
        if args.validate_only and args.overwrite:
            raise RunnerInputError("--overwrite cannot be used with --validate-only.")
        candle_path = _local_file(args.candles, "candles")
        decision_path = (
            _local_file(args.decisions, "decisions")
            if args.decisions is not None
            else None
        )
        historical_data = load_ohlcv_csv(candle_path)
        snapshots = list(replay_market_snapshots(historical_data))
        baseline_mode = args.baseline == BASELINE_ID
        evaluation_window = None
        if args.evaluation_start is not None or args.evaluation_end is not None:
            if args.evaluation_start is None or args.evaluation_end is None:
                raise RunnerInputError(
                    "--evaluation-start and --evaluation-end must be provided together."
                )
            if not baseline_mode:
                raise RunnerInputError(
                    "Evaluation ranges are supported only with --baseline "
                    f"{BASELINE_ID}."
                )
            evaluation_window = _evaluation_window(
                historical_data,
                snapshots,
                args.evaluation_start,
                args.evaluation_end,
            )
        if baseline_mode:
            decisions = None
            provider = DeterministicTechnicalBaselineProvider(
                symbol=historical_data.symbol,
                timeframe=historical_data.timeframe,
                evaluation_start=(
                    evaluation_window["start_utc"]
                    if evaluation_window is not None
                    else None
                ),
            )
            if evaluation_window is not None:
                provider.seed_previous_snapshot(
                    snapshots[evaluation_window["start_index"] - 1]
                )
            matched_timestamps = set()
        elif decision_path is not None:
            decisions = _load_decision_records(decision_path)
            provider = TimestampedDecisionProvider(
                decisions,
                symbol=historical_data.symbol,
                timeframe=historical_data.timeframe,
            )
            matched_timestamps = _validate_decision_timestamps(decisions, snapshots)
        else:
            raise RunnerInputError("Choose either --decisions or --baseline.")
        config = SpotSimulationConfig(
            initial_capital=args.initial_capital,
            quote_order_size=args.quote_order_size,
        )

        input_paths = (
            (candle_path, decision_path)
            if decision_path is not None
            else (candle_path,)
        )
        output_paths = None
        if args.output:
            output_paths = _output_paths(
                args.output,
                input_paths,
                overwrite=args.overwrite and not args.validate_only,
                check_existing=not args.validate_only,
            )
        elif not args.validate_only:
            raise RunnerInputError(
                "--output is required unless --validate-only is specified."
            )

        if args.validate_only:
            decision_description = (
                (
                    f"online {BASELINE_ID} provider for "
                    f"{evaluation_window['scored_candle_count']} scored candles "
                    f"with {evaluation_window['warmup_candle_count']} warm-up candles"
                    if evaluation_window is not None
                    else f"online {BASELINE_ID} provider for {len(snapshots)} replay timestamps"
                )
                if baseline_mode
                else f"{len(decisions)} supplied decisions"
            )
            timestamp_count = (
                evaluation_window["scored_candle_count"]
                if evaluation_window is not None
                else len(snapshots)
            )
            print(
                "Validation OK: "
                f"{len(historical_data.candles)} candles, "
                f"{decision_description}, "
                f"{0 if baseline_mode else timestamp_count - len(matched_timestamps)} "
                "missing decisions "
                "(missing decisions use HOLD)."
            )
            return 0

        if output_paths is None:
            raise RunnerInputError("An output JSON path is required.")

        simulation_data = (
            evaluation_window["simulation_data"]
            if evaluation_window is not None
            else historical_data
        )
        report_data = (
            evaluation_window["scored_data"]
            if evaluation_window is not None
            else historical_data
        )
        simulation_result = SimulatedSpotBroker(config).run(
            simulation_data,
            provider,
        )
        if evaluation_window is not None:
            simulation_result = _scored_simulation_result(
                simulation_result,
                evaluation_window,
            )
        report = build_performance_report(simulation_result, report_data)
        execution_diagnostics = _execution_diagnostics(
            simulation_result["events"]
        )
        decision_event_count = execution_diagnostics["decision_events"]["total"]
        supplied_decision_count = len(decisions) if decisions is not None else 0
        missing_count = (
            0
            if baseline_mode
            else (
                evaluation_window["scored_candle_count"]
                if evaluation_window is not None
                else len(snapshots)
            )
            - len(matched_timestamps)
        )
        scored_timestamp_count = (
            evaluation_window["scored_candle_count"]
            if evaluation_window is not None
            else len(snapshots)
        )
        report["metadata"]["runner"] = {
            "input_files": {
                "candles": candle_path.name,
                "decisions": (
                    decision_path.name
                    if decision_path is not None
                    else f"generated baseline: {BASELINE_ID}"
                ),
            },
            "decision_provider": (
                "deterministic_baseline" if baseline_mode else "user_supplied"
            ),
            "decision_provenance": (
                f"Generated by the fixed {BASELINE_ID} offline benchmark."
                if baseline_mode
                else "User-supplied local records; origin is unspecified."
            ),
            "decision_coverage": {
                "replay_timestamps": scored_timestamp_count,
                "supplied_records": supplied_decision_count,
                "generated_records": (
                    decision_event_count if baseline_mode else 0
                ),
                "matched_records": (
                    decision_event_count
                    if baseline_mode
                    else len(matched_timestamps)
                ),
                "missing_records": missing_count,
            },
            "execution_diagnostics": execution_diagnostics,
        }
        if evaluation_window is not None:
            report["metadata"]["runner"]["evaluation"] = (
                evaluation_window["metadata"]
            )
        if baseline_mode:
            report["metadata"]["runner"]["baseline"] = BASELINE_METADATA
        report["warnings"] = [
            (
                "This run evaluates a deterministic technical benchmark only; "
                "it is not the current LLM analyst or strategy."
                if baseline_mode
                else "This run evaluates only the supplied local decisions; it does not test the current LLM strategy."
            ),
            "Approximate historical OHLCV results do not establish future profitability.",
            "Decision events are not fills; diagnostics report simulated order outcomes separately.",
        ]
        if evaluation_window is not None:
            report["warnings"].append(
                "This is a chronological holdout evaluation of the fixed "
                "deterministic benchmark; earlier candles are warm-up context "
                "only, and results do not establish future profitability."
            )
        if missing_count:
            report["warnings"].append(
                f"{missing_count} replay timestamp(s) had no supplied decision and were treated as HOLD."
            )
        report["notice"] += (
            (
                " It uses the fixed deterministic technical benchmark only; "
                "it is not the current LLM analyst or strategy."
            )
            if baseline_mode
            else " It uses user-supplied local decisions only and does not test the current LLM strategy."
        )

        write_performance_report(report, *output_paths)
        print(
            "Offline report written: "
            f"{output_paths[0].name} and {output_paths[1].name}"
        )
        return 0
    except (
        DecisionValidationError,
        BaselineInputError,
        HistoricalDataError,
        MetricsInputError,
        ReplayInputError,
        RunnerInputError,
        SimulationInputError,
        OSError,
        csv.Error,
        json.JSONDecodeError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _evaluation_window(
    historical_data: HistoricalOHLCV,
    snapshots: list[Mapping[str, Any]],
    raw_start: str,
    raw_end: str,
) -> dict[str, Any]:
    start_utc = _parse_evaluation_timestamp(raw_start, "evaluation start")
    end_utc = _parse_evaluation_timestamp(raw_end, "evaluation end")
    if start_utc > end_utc:
        raise RunnerInputError(
            "Evaluation start must not be later than evaluation end."
        )

    start_text = _format_evaluation_timestamp(start_utc)
    end_text = _format_evaluation_timestamp(end_utc)
    snapshot_indices = {
        snapshot["decision_timestamp"]: index
        for index, snapshot in enumerate(snapshots)
    }
    if start_text not in snapshot_indices:
        raise RunnerInputError(
            "Evaluation start must match a UTC candle-close timestamp in the dataset."
        )
    if end_text not in snapshot_indices:
        raise RunnerInputError(
            "Evaluation end must match a UTC candle-close timestamp in the dataset."
        )
    start_index = snapshot_indices[start_text]
    end_index = snapshot_indices[end_text]
    if end_index <= start_index:
        raise RunnerInputError(
            "Evaluation range must include at least two scored candles."
        )
    if start_index == 0 or snapshots[start_index - 1].get("ready") is not True:
        raise RunnerInputError(
            "Insufficient indicator warm-up: the candle immediately before "
            "evaluation start must have ready indicators."
        )
    if snapshots[start_index].get("ready") is not True:
        raise RunnerInputError(
            "Evaluation start snapshot is not ready; choose a later range with "
            "sufficient prior candles."
        )

    candles = historical_data.candles
    warmup_count = start_index
    warmup = {
        "start_candle_open_utc": snapshots[0]["candle_open_timestamp"],
        "end_candle_close_utc": snapshots[start_index - 1][
            "decision_timestamp"
        ],
        "candle_count": warmup_count,
        "purpose": "indicator context only; no baseline decisions or simulated orders",
    }
    selected_candles = candles.iloc[start_index : end_index + 1].copy()
    simulation_candles = candles.iloc[: end_index + 1].copy()
    scored_data = HistoricalOHLCV(
        symbol=historical_data.symbol,
        timeframe=historical_data.timeframe,
        candles=selected_candles,
        gaps=(),
    )
    simulation_data = HistoricalOHLCV(
        symbol=historical_data.symbol,
        timeframe=historical_data.timeframe,
        candles=simulation_candles,
        gaps=(),
    )
    return {
        "start_utc": start_text,
        "end_utc": end_text,
        "start_index": start_index,
        "end_index": end_index,
        "scored_candle_count": end_index - start_index + 1,
        "warmup_candle_count": warmup_count,
        "scored_decision_timestamps": {
            snapshot["decision_timestamp"]
            for snapshot in snapshots[start_index : end_index + 1]
        },
        "scored_candle_open_timestamps": {
            snapshot["candle_open_timestamp"]
            for snapshot in snapshots[start_index : end_index + 1]
        },
        "scored_data": scored_data,
        "simulation_data": simulation_data,
        "metadata": {
            "mode": "chronological_out_of_sample",
            "evaluation_start_utc": start_text,
            "evaluation_end_utc": end_text,
            "evaluation_boundary_semantics": (
                "inclusive UTC candle-close timestamps; baseline decisions "
                "and metrics are restricted to this range"
            ),
            "scored_candle_count": end_index - start_index + 1,
            "warmup": warmup,
            "chronological_order": "preserved; no shuffling",
        },
    }


def _scored_simulation_result(
    simulation_result: Mapping[str, Any],
    evaluation_window: Mapping[str, Any],
) -> dict[str, Any]:
    result = dict(simulation_result)
    decisions = evaluation_window["scored_decision_timestamps"]
    candle_opens = evaluation_window["scored_candle_open_timestamps"]
    result["equity_curve"] = [
        point
        for point in simulation_result["equity_curve"]
        if point.get("decision_timestamp") in decisions
    ]
    result["events"] = [
        event
        for event in simulation_result["events"]
        if (
            event.get("event_type") == "DECISION"
            and event.get("decision_timestamp") in decisions
        )
        or (
            event.get("event_type") == "SIMULATED_FILL"
            and event.get("bar_open_timestamp") in candle_opens
        )
    ]
    if len(result["equity_curve"]) != evaluation_window["scored_candle_count"]:
        raise RunnerInputError(
            "Simulator output does not align with the selected evaluation range."
        )
    return result


def _parse_evaluation_timestamp(value: str, label: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise RunnerInputError(
            f"{label} must be an explicit UTC ISO-8601 candle-close timestamp."
        )
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise RunnerInputError(
            f"{label} must be an explicit UTC ISO-8601 candle-close timestamp."
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise RunnerInputError(f"{label} must use an explicit UTC timezone.")
    return parsed.astimezone(timezone.utc)


def _format_evaluation_timestamp(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def _execution_diagnostics(events: list[Mapping[str, Any]]) -> dict[str, Any]:
    decisions = [
        event for event in events if event.get("event_type") == "DECISION"
    ]
    orders = [
        event for event in events if event.get("event_type") == "SIMULATED_FILL"
    ]
    decision_signals = {
        signal: sum(event.get("signal") == signal for event in decisions)
        for signal in ("BUY", "SELL", "HOLD")
    }
    decision_outcomes: dict[str, int] = {}
    for event in decisions:
        outcome = event.get("outcome")
        if isinstance(outcome, str):
            decision_outcomes[outcome] = decision_outcomes.get(outcome, 0) + 1

    order_statuses = {
        status: sum(event.get("status") == status for event in orders)
        for status in ("FILLED", "PARTIAL", "REJECTED")
    }
    orders_by_reason: dict[str, dict[str, int]] = {}
    for event in orders:
        reason = event.get("reason")
        status = event.get("status")
        if isinstance(reason, str) and isinstance(status, str):
            reason_statuses = orders_by_reason.setdefault(reason, {})
            reason_statuses[status] = reason_statuses.get(status, 0) + 1

    ignored_outcomes = {
        outcome: decision_outcomes.get(outcome, 0)
        for outcome in (
            "IGNORED_OPEN_POSITION",
            "IGNORED_EXIT_PENDING",
            "NO_NEXT_CANDLE",
        )
    }
    return {
        "decision_events": {
            "total": len(decisions),
            "by_signal": decision_signals,
            "by_outcome": decision_outcomes,
        },
        "simulated_orders": {
            "total": len(orders),
            "by_status": order_statuses,
            "by_reason": orders_by_reason,
        },
        "ignored_decisions": {
            "total": sum(ignored_outcomes.values()),
            "by_outcome": ignored_outcomes,
        },
    }


def _local_file(value: str, label: str) -> Path:
    raw_path = os.fspath(value)
    if not raw_path.strip():
        raise RunnerInputError(f"{label} path must not be empty.")
    is_windows_drive = len(raw_path) >= 3 and raw_path[1:3] in {":\\", ":/"}
    if (
        raw_path.startswith(("\\\\", "//"))
        or (urlsplit(raw_path).scheme and not is_windows_drive)
    ):
        raise RunnerInputError(f"{label} must be a local filesystem path.")
    path = Path(raw_path).expanduser()
    if not path.is_file():
        raise RunnerInputError(f"{label} file does not exist: {path.name}.")
    return path


def _load_decision_records(path: Path) -> list[Mapping[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        try:
            with path.open("r", encoding="utf-8-sig") as source:
                records = json.load(source)
        except json.JSONDecodeError as error:
            raise RunnerInputError(
                f"Decision JSON is invalid at line {error.lineno}, column {error.colno}."
            ) from error
        if not isinstance(records, list):
            raise RunnerInputError(
                "Decision JSON must contain a top-level array of decision objects."
            )
        return records
    if suffix != ".csv":
        raise RunnerInputError("Decision file must have a .json or .csv extension.")

    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise RunnerInputError("Decision CSV is empty or has no header row.")
        if len(set(fieldnames)) != len(fieldnames):
            raise RunnerInputError("Decision CSV header contains duplicate columns.")
        columns = set(fieldnames)
        missing = _REQUIRED_DECISION_COLUMNS - columns
        extra = columns - _REQUIRED_DECISION_COLUMNS - _OPTIONAL_DECISION_COLUMNS
        if missing or extra:
            details = []
            if missing:
                details.append("missing " + ", ".join(sorted(missing)))
            if extra:
                details.append("unsupported " + ", ".join(sorted(extra)))
            raise RunnerInputError(
                "Decision CSV columns are invalid: " + "; ".join(details) + "."
            )

        records = []
        for row_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise RunnerInputError(
                    f"Decision CSV row {row_number} has the wrong number of columns."
                )
            record: dict[str, Any] = {
                name: row[name] for name in _REQUIRED_DECISION_COLUMNS
            }
            confidence = row.get("confidence")
            if confidence is not None and confidence.strip():
                try:
                    record["confidence"] = int(confidence)
                except ValueError as error:
                    raise RunnerInputError(
                        f"Decision CSV row {row_number} confidence must be an integer."
                    ) from error
            raw_levels = row.get("risk_levels")
            if raw_levels is not None and raw_levels.strip():
                try:
                    record["risk_levels"] = json.loads(raw_levels)
                except json.JSONDecodeError as error:
                    raise RunnerInputError(
                        f"Decision CSV row {row_number} risk_levels must be a JSON object."
                    ) from error
            records.append(record)
        return records


def _validate_decision_timestamps(
    decisions: list[Mapping[str, Any]],
    snapshots: list[dict[str, Any]],
) -> set[str]:
    expected = {snapshot["decision_timestamp"] for snapshot in snapshots}
    matched = set()
    unexpected = set()
    for decision in decisions:
        timestamp = decision["decision_timestamp"]
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if parsed.utcoffset() != timedelta(0):
            raise DecisionValidationError(
                "Decision timestamps must be UTC close timestamps (use Z or +00:00)."
            )
        normalized = parsed.astimezone(timezone.utc).isoformat().replace(
            "+00:00", "Z"
        )
        if normalized in expected:
            matched.add(normalized)
        else:
            unexpected.add(normalized)
    if unexpected:
        examples = ", ".join(sorted(unexpected)[:3])
        raise DecisionValidationError(
            "Decision timestamp(s) do not match a candle close in this file: "
            f"{examples}."
        )
    return matched


def _output_paths(
    value: str,
    input_paths: tuple[Path, ...],
    *,
    overwrite: bool,
    check_existing: bool,
) -> tuple[Path, Path]:
    raw_path = os.fspath(value)
    is_windows_drive = len(raw_path) >= 3 and raw_path[1:3] in {":\\", ":/"}
    if (
        not raw_path.strip()
        or raw_path.startswith(("\\\\", "//"))
        or (urlsplit(raw_path).scheme and not is_windows_drive)
    ):
        raise RunnerInputError("Output must be a local filesystem path.")
    json_path = Path(raw_path).expanduser()
    if json_path.suffix.lower() != ".json":
        raise RunnerInputError("--output must name a .json file.")
    markdown_path = json_path.with_suffix(".md")
    output_paths = (json_path, markdown_path)

    input_targets = {
        os.path.normcase(os.fspath(path.resolve())) for path in input_paths
    }
    resolved_outputs = [
        os.path.normcase(os.fspath(path.resolve())) for path in output_paths
    ]
    aliases_input = any(path in input_targets for path in resolved_outputs)
    if not aliases_input:
        aliases_input = any(
            output.exists()
            and os.path.samefile(output, input_path)
            for output in output_paths
            for input_path in input_paths
        )
    if aliases_input:
        raise RunnerInputError("Report output must not overwrite an input file.")
    if resolved_outputs[0] == resolved_outputs[1]:
        raise RunnerInputError("JSON and Markdown output paths must be different.")
    if check_existing:
        for path in output_paths:
            if path.exists() and path.is_dir():
                raise RunnerInputError(f"Report output is a directory: {path.name}.")
        if not overwrite and any(path.exists() for path in output_paths):
            raise RunnerInputError(
                "A report output already exists; choose another path or pass --overwrite."
            )
    return output_paths


if __name__ == "__main__":
    raise SystemExit(main())
