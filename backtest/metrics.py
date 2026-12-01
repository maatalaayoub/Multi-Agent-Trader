"""Deterministic offline metrics and reports for simulated Spot runs."""

import json
import math
import os
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .data import HistoricalOHLCV, _timeframe_interval


_SECONDS_PER_YEAR = 365.2425 * 24 * 60 * 60
_MAX_CAPITAL = 1_000_000_000_000.0
_FEE_RECONCILIATION_REL_TOL = 1e-9
_FEE_RECONCILIATION_ABS_TOL = 1e-8


class MetricsInputError(ValueError):
    """Raised when simulator output or local data cannot support a report."""


def build_performance_report(
    simulation_result: Mapping[str, Any],
    historical_data: HistoricalOHLCV,
) -> dict[str, Any]:
    """Build metrics and comparable baselines from one offline simulator run.

    Returns only deterministic values: no generation timestamp, network calls,
    credentials, model calls, or simulation changes are involved.
    """
    context = _validate_inputs(simulation_result, historical_data)
    initial_capital = context["initial_capital"]
    sample_points = context["sample_points"]
    start_timestamp = context["start_timestamp"]
    timestamps = [start_timestamp] + [
        point["timestamp"] for point in sample_points
    ]

    completed_trades, open_trade_count = _completed_trade_pnls(
        context["events"], context["symbol"]
    )
    strategy_metrics = _calculate_metrics(
        initial_equity=initial_capital,
        sample_points=sample_points,
        all_timestamps=timestamps,
        total_fees=context["total_fees"],
        turnover_quote=context["turnover_quote"],
        completed_trades=completed_trades,
        open_trade_count=open_trade_count,
        periods_per_year=context["periods_per_year"],
    )
    strategy_metrics["realized_pnl_quote"] = _finite_number(
        simulation_result.get("realized_pnl"),
        "realized_pnl",
    )
    strategy_metrics["unrealized_pnl_quote"] = _finite_number(
        simulation_result.get("unrealized_pnl"),
        "unrealized_pnl",
    )

    no_trade_points = [
        {
            "timestamp": point["timestamp"],
            "equity": initial_capital,
            "mark_price": point["mark_price"],
            "quote_cash": initial_capital,
            "base_inventory": {},
        }
        for point in sample_points
    ]
    no_trade_metrics = _calculate_metrics(
        initial_equity=initial_capital,
        sample_points=no_trade_points,
        all_timestamps=timestamps,
        total_fees=0.0,
        turnover_quote=0.0,
        completed_trades=[],
        open_trade_count=0,
        periods_per_year=context["periods_per_year"],
    )

    buy_hold_points, buy_hold_details = _buy_and_hold_points(
        historical_data=historical_data,
        sample_points=sample_points,
        initial_capital=initial_capital,
        assumptions=context["assumptions"],
    )
    buy_hold_metrics = _calculate_metrics(
        initial_equity=initial_capital,
        sample_points=buy_hold_points,
        all_timestamps=timestamps,
        total_fees=buy_hold_details["fees"],
        turnover_quote=buy_hold_details["turnover"],
        completed_trades=[],
        open_trade_count=1 if buy_hold_details["quantity"] > 0 else 0,
        periods_per_year=context["periods_per_year"],
    )

    report = {
        "report_type": "offline_spot_simulation_performance",
        "notice": (
            "Approximate OHLCV simulation only. This report does not establish "
            "future performance, profitability, or suitability for real-money trading."
        ),
        "metadata": {
            "symbol": context["symbol"],
            "timeframe": context["timeframe"],
            "data_period": {
                "start_candle_open": _format_timestamp(start_timestamp),
                "end_candle_close": _format_timestamp(context["end_timestamp"]),
                "candle_count": len(sample_points),
            },
            "starting_capital_quote": initial_capital,
            "quote_currency": context["quote_currency"],
            "cost_assumptions": dict(context["assumptions"]),
            "fill_assumptions": context["fill_assumptions"],
            "sampling_frequency": (
                f"one close-marked observation per {context['timeframe']} candle"
            ),
            "annualization_assumptions": {
                "periods_per_year": context["periods_per_year"],
                "year_definition": "365.2425 days; continuous 24/7 markets",
                "sharpe_risk_free_rate_annual_pct": 0.0,
                "sortino_target_period_return_pct": 0.0,
                "return_statistic": "simple close-to-close returns; first from starting capital",
            },
            "metric_definitions": {
                "gross_return_before_fees": (
                    "Ending equity plus fees paid, minus starting capital; "
                    "spread and slippage remain included."
                ),
                "turnover_ratio": (
                    "Sum of filled buy and sell quote notionals divided by starting capital."
                ),
                "exposure": (
                    "Base inventory marked at each candle close divided by marked equity."
                ),
                "trade_statistics": (
                    "Completed long round trips derived from fills; open positions "
                    "are excluded from win/loss statistics."
                ),
                "max_drawdown_duration": (
                    "From the peak before the deepest drawdown until recovery to "
                    "that peak, or through the final sample if unrecovered."
                ),
            },
        },
        "metrics": strategy_metrics,
        "baselines": {
            "no_trade_cash": {
                "label": "No-trade cash baseline (not a strategy result)",
                "metrics": no_trade_metrics,
            },
            "buy_and_hold_spot": {
                "label": "Buy-and-hold Spot baseline (not a strategy result)",
                "assumptions": {
                    "entry": (
                        "Invest available starting cash at the first candle open "
                        "with a completed prior candle available (the second candle "
                        "in this data range), reserving enough quote for the taker fee."
                    ),
                    "liquidity": (
                        "The maximum participation fraction is applied to the "
                        "preceding completed candle's reported volume; any unfilled "
                        "cash remains cash. With fewer than two candles, no entry occurs."
                    ),
                    "end_state": (
                        "No forced liquidation; remaining base is marked at the "
                        "same final candle close."
                    ),
                },
                "ending_inventory": (
                    {context["symbol"]: buy_hold_details["quantity"]}
                    if buy_hold_details["quantity"] > 0
                    else {}
                ),
                "metrics": buy_hold_metrics,
            },
        },
        "ending_state": {
            "quote_cash": context["quote_cash"],
            "base_inventory": context["base_inventory"],
            "open_positions": context["open_positions"],
            "final_marked_equity": strategy_metrics["final_equity_quote"],
        },
    }
    try:
        json.dumps(report, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise MetricsInputError(
            "The performance report contains a non-JSON-safe value."
        ) from error
    return report


def render_performance_report_markdown(report: Mapping[str, Any]) -> str:
    """Render a stable Markdown summary without adding a generated-at time."""
    if not isinstance(report, Mapping):
        raise MetricsInputError("report must be a mapping.")
    metadata = report.get("metadata")
    metrics = report.get("metrics")
    baselines = report.get("baselines")
    if not all(isinstance(value, Mapping) for value in (metadata, metrics, baselines)):
        raise MetricsInputError("report is missing metadata, metrics, or baselines.")

    period = metadata["data_period"]
    assumptions = metadata["cost_assumptions"]
    rows = (
        ("Initial equity", "initial_equity_quote"),
        ("Final marked equity", "final_equity_quote"),
        ("Net return", "net_return_pct"),
        ("Gross return before fees", "gross_return_before_fees_pct"),
        ("Maximum drawdown", "max_drawdown_pct"),
        ("Maximum drawdown duration", "max_drawdown_duration_periods"),
        ("Annualized volatility", "annualized_volatility_pct"),
        ("Sharpe ratio", "sharpe_ratio"),
        ("Sortino ratio", "sortino_ratio"),
        ("Turnover", "turnover_quote"),
        ("Turnover / starting capital", "turnover_ratio"),
        ("Total fees", "total_fees_quote"),
        ("Average exposure", "average_exposure_pct"),
        ("Time in market", "time_in_market_pct"),
        ("Completed trades", "trade_count"),
        ("Win rate", "win_rate_pct"),
        ("Average win", "average_win_quote"),
        ("Average loss", "average_loss_quote"),
        ("Profit factor", "profit_factor"),
    )
    unavailable = metrics.get("unavailable_reasons", {})
    lines = [
        "# Offline Simulated Spot Performance Report",
        "",
        f"> **Approximate OHLCV simulation only.** {report.get('notice', '')}",
        "",
        "## Run",
        "",
        f"- Symbol / timeframe: `{metadata['symbol']}` / `{metadata['timeframe']}`",
        f"- Data period: `{period['start_candle_open']}` to `{period['end_candle_close']}`",
        f"- Candles: {period['candle_count']}",
        f"- Starting capital: {_format_value(metadata['starting_capital_quote'])} "
        f"{metadata['quote_currency']}",
        f"- Sampling: {metadata['sampling_frequency']}",
        "",
        "## Cost and liquidity assumptions",
        "",
        "| Assumption | Value |",
        "|---|---:|",
    ]
    for key in (
        "quote_order_size",
        "taker_fee_rate",
        "spread_bps",
        "slippage_bps",
        "max_participation_fraction",
    ):
        lines.append(f"| {key} | {_format_value(assumptions[key])} |")
    fill_assumptions = metadata["fill_assumptions"]
    lines.extend(
        [
            f"| Signal fill timing | {fill_assumptions['signal_fill_timing']} |",
            "| Participation volume reference | "
            f"{fill_assumptions['participation_volume_reference']} |",
        ]
    )

    lines.extend(["", "## Simulation metrics", "", "| Metric | Value |", "|---|---:|"])
    for label, key in rows:
        value = metrics.get(key)
        if value is None:
            reason = unavailable.get(key, "Not defined for this run.")
            rendered = f"Unavailable — {reason}"
        else:
            rendered = _format_metric(key, value)
        lines.append(f"| {label} | {rendered} |")

    runner = metadata.get("runner")
    if isinstance(runner, Mapping):
        inputs = runner.get("input_files", {})
        coverage = runner.get("decision_coverage", {})
        diagnostics = runner.get("execution_diagnostics", {})
        baseline = runner.get("baseline")
        if runner.get("decision_provider") == "deterministic_baseline":
            if not isinstance(baseline, Mapping):
                raise MetricsInputError(
                    "deterministic baseline report metadata is missing its rules."
                )
            parameters = baseline.get("parameters", {})
            lines.extend(
                [
                    "",
                    "## Decision provider: deterministic technical benchmark",
                    "",
                    "> This is a fixed offline benchmark, not the current LLM "
                    "analyst or strategy. Its results do not establish future "
                    "profitability or real-money suitability.",
                    "",
                    f"- Benchmark: {baseline.get('label', 'unavailable')}",
                    f"- Entry rule: {baseline.get('entry_rule', 'unavailable')}",
                    f"- Exit rule: {baseline.get('exit_rule', 'unavailable')}",
                    f"- Warm-up rule: {baseline.get('warmup_rule', 'unavailable')}",
                    f"- Risk rule: {baseline.get('risk_rule', 'unavailable')}",
                    f"- Look-ahead policy: {baseline.get('lookahead_policy', 'unavailable')}",
                    f"- Fixed parameters: `{json.dumps(parameters, sort_keys=True)}`",
                    f"- Sell policy: {baseline.get('sell_policy', 'unavailable')}",
                    "- Protective-exit policy: "
                    f"{baseline.get('protective_exit_policy', 'unavailable')}",
                ]
            )
        lines.extend(
            [
                "",
                "## Run inputs and decision provenance",
                "",
                f"- Candle input: `{inputs.get('candles', 'unavailable')}`",
                f"- Decision input: `{inputs.get('decisions', 'unavailable')}`",
                f"- Decision provenance: {runner.get('decision_provenance', 'unspecified')}",
                "- Decision coverage: "
                f"{coverage.get('matched_records', 0)} matched / "
                f"{coverage.get('replay_timestamps', 0)} replay timestamps; "
                f"{coverage.get('missing_records', 0)} missing.",
            ]
        )
        evaluation = runner.get("evaluation")
        if isinstance(evaluation, Mapping):
            warmup = evaluation.get("warmup", {})
            if not isinstance(warmup, Mapping):
                raise MetricsInputError(
                    "Evaluation report metadata has an invalid warm-up range."
                )
            lines.extend(
                [
                    "",
                    "## Chronological out-of-sample evaluation",
                    "",
                    "- Evaluation UTC close range (inclusive): "
                    f"`{evaluation.get('evaluation_start_utc', 'unavailable')}` "
                    f"to `{evaluation.get('evaluation_end_utc', 'unavailable')}`",
                    f"- Scored candles: {evaluation.get('scored_candle_count', 0)}",
                    "- Warm-up UTC range: "
                    f"`{warmup.get('start_candle_open_utc', 'unavailable')}` "
                    f"to `{warmup.get('end_candle_close_utc', 'unavailable')}`",
                    f"- Warm-up candles excluded from scoring: "
                    f"{warmup.get('candle_count', 0)}",
                    f"- Warm-up purpose: {warmup.get('purpose', 'unavailable')}",
                    f"- Order: {evaluation.get('chronological_order', 'unavailable')}",
                ]
            )
        if isinstance(diagnostics, Mapping):
            decision_events = diagnostics.get("decision_events", {})
            order_events = diagnostics.get("simulated_orders", {})
            ignored_decisions = diagnostics.get("ignored_decisions", {})
            if all(
                isinstance(value, Mapping)
                for value in (decision_events, order_events, ignored_decisions)
            ):
                order_statuses = order_events.get("by_status", {})
                ignored_outcomes = ignored_decisions.get("by_outcome", {})
                lines.extend(
                    [
                        "",
                        "### Decision and execution diagnostics",
                        "",
                        f"- Baseline decisions generated: {coverage.get('generated_records', 0)}",
                        "- Provider decision events (not fills): "
                        f"{decision_events.get('total', 0)}; by signal "
                        f"`{json.dumps(decision_events.get('by_signal', {}), sort_keys=True)}`.",
                        "- Simulated order events: "
                        f"{order_events.get('total', 0)} total; "
                        f"{order_statuses.get('FILLED', 0)} filled, "
                        f"{order_statuses.get('PARTIAL', 0)} partial, "
                        f"{order_statuses.get('REJECTED', 0)} rejected.",
                        "- Ignored/no-execution decisions: "
                        f"{ignored_decisions.get('total', 0)}; by outcome "
                        f"`{json.dumps(ignored_outcomes, sort_keys=True)}`.",
                    ]
                )
        lines.extend(["", "### Warnings", ""])
        for warning in report.get("warnings", []):
            lines.append(f"- {warning}")

        ending_state = report.get("ending_state", {})
        if isinstance(ending_state, Mapping):
            inventory = ending_state.get("base_inventory", {})
            open_positions = ending_state.get("open_positions", {})
            lines.extend(
                [
                    "",
                    "## Ending state",
                    "",
                    f"- Quote cash: {_format_value(ending_state.get('quote_cash'))}",
                    "- Base inventory: "
                    + (
                        json.dumps(inventory, sort_keys=True)
                        if inventory
                        else "none"
                    ),
                    "- Open positions: "
                    + (
                        json.dumps(open_positions, sort_keys=True)
                        if open_positions
                        else "none"
                    ),
                ]
            )

    lines.extend(
        [
            "",
            "## Baselines (not strategy results)",
            "",
            "| Baseline | Initial equity | Final equity | Net return | Max drawdown | Fees |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for baseline_name in ("no_trade_cash", "buy_and_hold_spot"):
        baseline = baselines[baseline_name]
        baseline_metrics = baseline["metrics"]
        lines.append(
            f"| {baseline['label']} "
            f"| {_format_value(baseline_metrics['initial_equity_quote'])} "
            f"| {_format_value(baseline_metrics['final_equity_quote'])} "
            f"| {_format_metric('net_return_pct', baseline_metrics['net_return_pct'])} "
            f"| {_format_metric('max_drawdown_pct', baseline_metrics['max_drawdown_pct'])} "
            f"| {_format_value(baseline_metrics['total_fees_quote'])} |"
        )
    lines.extend(
        [
            "",
            "Sharpe uses zero risk-free return; Sortino uses a zero per-period target. "
            "Both use simple returns sampled once per candle and the annualization "
            "assumption shown above. Undefined metrics are reported as unavailable.",
            "",
            "No open position is forcibly closed by reporting. Ending inventory is "
            "marked at the simulator's final close; this report does not establish "
            "future profitability or real-money suitability.",
            "",
        ]
    )
    return "\n".join(lines)


def write_performance_report(
    report: Mapping[str, Any],
    json_path: str | os.PathLike[str],
    markdown_path: str | os.PathLike[str],
) -> None:
    """Write deterministic JSON and Markdown reports to caller-chosen local paths."""
    if not isinstance(report, Mapping):
        raise MetricsInputError("report must be a mapping.")
    json_file = Path(json_path)
    markdown_file = Path(markdown_path)
    if json_file.resolve() == markdown_file.resolve():
        raise MetricsInputError("JSON and Markdown report paths must be different.")

    json_text = json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
    markdown_text = render_performance_report_markdown(report)
    for path, content in (
        (json_file, json_text),
        (markdown_file, markdown_text),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as output:
            output.write(content)


def _validate_inputs(
    simulation_result: Mapping[str, Any],
    historical_data: HistoricalOHLCV,
) -> dict[str, Any]:
    if not isinstance(simulation_result, Mapping):
        raise MetricsInputError("simulation_result must be a mapping.")
    if not isinstance(historical_data, HistoricalOHLCV):
        raise MetricsInputError("historical_data must be HistoricalOHLCV.")
    if historical_data.gaps:
        raise MetricsInputError("Performance reports require gap-free historical data.")
    if simulation_result.get("symbol") != historical_data.symbol:
        raise MetricsInputError("Simulation symbol does not match historical data.")
    if simulation_result.get("timeframe") != historical_data.timeframe:
        raise MetricsInputError("Simulation timeframe does not match historical data.")

    initial_capital = _finite_number(
        simulation_result.get("initial_capital"), "initial_capital"
    )
    if initial_capital <= 0 or initial_capital > _MAX_CAPITAL:
        raise MetricsInputError("initial_capital is outside the simulator's safe range.")
    _finite_number(simulation_result.get("marked_equity"), "marked_equity", minimum=0.0)
    assumptions = _validate_assumptions(
        simulation_result.get("assumptions"), initial_capital
    )
    fill_assumptions = {
        "signal_fill_timing": "next candle open",
        "participation_volume_reference": (
            "preceding completed candle's reported base volume as a pre-open "
            "estimate; the first candle has no estimate and a zero fill cap"
        ),
    }

    curve = simulation_result.get("equity_curve")
    if not isinstance(curve, Sequence) or isinstance(curve, (str, bytes)) or not curve:
        raise MetricsInputError("simulation_result.equity_curve must be non-empty.")
    candles = historical_data.candles
    if len(candles) != len(curve):
        raise MetricsInputError(
            "Equity curve length must match the supplied historical candle series."
        )
    interval_seconds = float(_timeframe_interval(historical_data.timeframe).total_seconds())
    if interval_seconds <= 0:
        raise MetricsInputError("Historical timeframe must have a positive interval.")
    interval = timedelta(seconds=interval_seconds)

    sample_points = []
    start_timestamp = None
    previous_timestamp = None
    previous_open_timestamp = None
    previous_curve_fees = 0.0
    for index, ((_, row), raw_point) in enumerate(zip(candles.iterrows(), curve)):
        if not isinstance(raw_point, Mapping):
            raise MetricsInputError(f"Equity curve point {index} must be a mapping.")
        open_timestamp = _parse_timestamp(row["timestamp"], f"candle {index} timestamp")
        if (
            previous_open_timestamp is not None
            and open_timestamp - previous_open_timestamp != interval
        ):
            raise MetricsInputError(
                "Historical candles must be contiguous for annualized metrics."
            )
        previous_open_timestamp = open_timestamp
        expected_close_timestamp = open_timestamp + interval
        if start_timestamp is None:
            start_timestamp = open_timestamp
        close_timestamp = _parse_timestamp(
            raw_point.get("decision_timestamp"),
            f"equity curve point {index} decision_timestamp",
        )
        if close_timestamp != expected_close_timestamp:
            raise MetricsInputError(
                f"Equity curve point {index} does not align with its candle close."
            )
        if previous_timestamp is not None and close_timestamp <= previous_timestamp:
            raise MetricsInputError("Equity curve timestamps must be strictly increasing.")
        previous_timestamp = close_timestamp

        mark_price = _finite_number(raw_point.get("mark_price"), "mark_price")
        candle_close = _finite_number(row["close"], "candle close")
        if not math.isclose(mark_price, candle_close, rel_tol=1e-12, abs_tol=1e-12):
            raise MetricsInputError(
                f"Equity curve point {index} mark_price does not match historical close."
            )
        equity = _finite_number(
            raw_point.get("marked_equity"), "equity curve marked_equity", minimum=0.0
        )
        point_fees = _finite_number(
            raw_point.get("fees_paid"), "equity curve fees_paid", minimum=0.0
        )
        _finite_number(raw_point.get("realized_pnl"), "equity curve realized_pnl")
        _finite_number(raw_point.get("unrealized_pnl"), "equity curve unrealized_pnl")
        if point_fees < previous_curve_fees:
            raise MetricsInputError("Cumulative equity-curve fees cannot decrease.")
        previous_curve_fees = point_fees
        quote_cash = _finite_number(
            raw_point.get("quote_cash"), "equity curve quote_cash", minimum=0.0
        )
        inventory = raw_point.get("base_inventory")
        if not isinstance(inventory, Mapping):
            raise MetricsInputError(
                f"Equity curve point {index} base_inventory must be a mapping."
            )
        base_quantity = _finite_number(
            inventory.get(historical_data.symbol, 0.0),
            "equity curve base inventory",
            minimum=0.0,
        )
        other_inventory = sum(
            _finite_number(value, "equity curve base inventory", minimum=0.0)
            for symbol, value in inventory.items()
            if symbol != historical_data.symbol
        )
        if other_inventory > 0:
            raise MetricsInputError(
                "A one-symbol simulation report cannot include other-symbol inventory."
            )
        expected_equity = quote_cash + base_quantity * mark_price
        if not math.isfinite(expected_equity) or not math.isclose(
            equity, expected_equity, rel_tol=1e-9, abs_tol=1e-8
        ):
            raise MetricsInputError(
                f"Equity curve point {index} does not reconcile to cash and marked inventory."
            )
        sample_points.append(
            {
                "timestamp": close_timestamp,
                "mark_price": mark_price,
                "equity": equity,
                "quote_cash": quote_cash,
                "base_inventory": {historical_data.symbol: base_quantity}
                if base_quantity > 0
                else {},
            }
        )

    if start_timestamp is None or previous_timestamp is None:
        raise MetricsInputError("Historical data has no candles.")
    if simulation_result.get("final_mark_price") is None or not math.isclose(
        _finite_number(simulation_result["final_mark_price"], "final_mark_price"),
        sample_points[-1]["mark_price"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise MetricsInputError("final_mark_price does not match the final equity sample.")
    if not math.isclose(
        _finite_number(simulation_result["marked_equity"], "marked_equity"),
        sample_points[-1]["equity"],
        rel_tol=1e-9,
        abs_tol=1e-8,
    ):
        raise MetricsInputError("marked_equity does not match the final equity sample.")
    quote_cash = _finite_number(
        simulation_result.get("quote_cash"), "quote_cash", minimum=0.0
    )
    if not math.isclose(
        quote_cash,
        sample_points[-1]["quote_cash"],
        rel_tol=1e-9,
        abs_tol=1e-8,
    ):
        raise MetricsInputError("quote_cash does not match the final equity sample.")
    reported_inventory = simulation_result.get("base_inventory")
    open_positions = simulation_result.get("open_positions")
    if not isinstance(reported_inventory, Mapping):
        raise MetricsInputError("base_inventory must be a mapping.")
    if not isinstance(open_positions, Mapping):
        raise MetricsInputError("open_positions must be a mapping.")
    final_quantity = _finite_number(
        reported_inventory.get(historical_data.symbol, 0.0),
        "base_inventory",
        minimum=0.0,
    )
    if any(
        _finite_number(value, "base_inventory", minimum=0.0) > 0
        for symbol, value in reported_inventory.items()
        if symbol != historical_data.symbol
    ):
        raise MetricsInputError(
            "A one-symbol simulation report cannot include other-symbol inventory."
        )
    curve_final_quantity = sample_points[-1]["base_inventory"].get(
        historical_data.symbol, 0.0
    )
    if not math.isclose(final_quantity, curve_final_quantity, rel_tol=1e-9, abs_tol=1e-12):
        raise MetricsInputError(
            "base_inventory does not match the final equity sample."
        )
    if bool(final_quantity > 0) != bool(open_positions):
        raise MetricsInputError("open_positions does not match ending inventory.")
    final_curve_point = curve[-1]
    for field in ("realized_pnl", "unrealized_pnl"):
        if not math.isclose(
            _finite_number(simulation_result.get(field), field),
            _finite_number(final_curve_point.get(field), f"equity curve {field}"),
            rel_tol=1e-9,
            abs_tol=1e-8,
        ):
            raise MetricsInputError(f"{field} does not match the final equity sample.")

    events = simulation_result.get("events")
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        raise MetricsInputError("simulation_result.events must be a sequence.")
    total_fees, turnover_quote = _event_totals(events, historical_data.symbol)
    reported_fees = _finite_number(
        simulation_result.get("fees_paid"), "fees_paid", minimum=0.0
    )
    final_curve_fees = _finite_number(
        curve[-1].get("fees_paid"),
        "final equity-curve fees_paid",
        minimum=0.0,
    )
    if not math.isclose(
        final_curve_fees,
        reported_fees,
        rel_tol=_FEE_RECONCILIATION_REL_TOL,
        abs_tol=_FEE_RECONCILIATION_ABS_TOL,
    ):
        raise MetricsInputError(
            "Final equity-curve fees_paid does not reconcile with result fees."
        )
    if not math.isclose(
        total_fees,
        reported_fees,
        rel_tol=_FEE_RECONCILIATION_REL_TOL,
        abs_tol=_FEE_RECONCILIATION_ABS_TOL,
    ):
        raise MetricsInputError("fees_paid does not reconcile with simulated fill events.")

    periods_per_year = _SECONDS_PER_YEAR / interval_seconds
    end_timestamp = previous_timestamp
    return {
        "symbol": historical_data.symbol,
        "timeframe": historical_data.timeframe,
        "quote_currency": simulation_result.get("quote_currency"),
        "initial_capital": initial_capital,
        "assumptions": assumptions,
        "fill_assumptions": fill_assumptions,
        "events": events,
        "total_fees": reported_fees,
        "quote_cash": quote_cash,
        "base_inventory": dict(reported_inventory),
        "open_positions": dict(open_positions),
        "turnover_quote": turnover_quote,
        "sample_points": sample_points,
        "start_timestamp": start_timestamp,
        "end_timestamp": end_timestamp,
        "periods_per_year": periods_per_year,
    }


def _validate_assumptions(
    value: Any, initial_capital: float
) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise MetricsInputError("simulator assumptions must be a mapping.")
    if value.get("signal_fill_timing") != "next_candle_open":
        raise MetricsInputError("Unsupported or missing signal fill-timing assumption.")
    if value.get("participation_volume_reference") != "previous_completed_candle":
        raise MetricsInputError(
            "Unsupported or missing participation-volume reference assumption."
        )
    required = (
        "quote_order_size",
        "taker_fee_rate",
        "spread_bps",
        "slippage_bps",
        "max_participation_fraction",
    )
    assumptions = {
        name: _finite_number(value.get(name), f"assumptions.{name}")
        for name in required
    }
    if not 0 < assumptions["quote_order_size"] <= initial_capital:
        raise MetricsInputError("assumptions.quote_order_size is outside its safe range.")
    if not 0 <= assumptions["taker_fee_rate"] <= 0.10:
        raise MetricsInputError("assumptions.taker_fee_rate is outside its safe range.")
    for name in ("spread_bps", "slippage_bps"):
        if not 0 <= assumptions[name] <= 1_000:
            raise MetricsInputError(f"assumptions.{name} is outside its safe range.")
    if not 0 < assumptions["max_participation_fraction"] <= 1:
        raise MetricsInputError(
            "assumptions.max_participation_fraction is outside its safe range."
        )
    return assumptions


def _event_totals(
    events: Sequence[Any], symbol: str
) -> tuple[float, float]:
    fees = 0.0
    turnover = 0.0
    for index, event in enumerate(events):
        if not isinstance(event, Mapping):
            raise MetricsInputError(f"Simulation event {index} must be a mapping.")
        if event.get("event_type") != "SIMULATED_FILL":
            continue
        if event.get("symbol") != symbol:
            raise MetricsInputError(
                f"Simulation event {index} symbol does not match the report."
            )
        fee = _finite_number(event.get("fee_quote"), "event fee_quote", minimum=0.0)
        gross = _finite_number(event.get("gross_quote"), "event gross_quote", minimum=0.0)
        quantity = _finite_number(
            event.get("filled_quantity"), "event filled_quantity", minimum=0.0
        )
        fees += fee
        if quantity > 0:
            if event.get("status") not in {"FILLED", "PARTIAL"}:
                raise MetricsInputError(
                    f"Simulation event {index} has a fill with an invalid status."
                )
            turnover += gross
        if not math.isfinite(fees) or not math.isfinite(turnover):
            raise MetricsInputError("Simulation event totals are not finite.")
    return fees, turnover


def _completed_trade_pnls(
    events: Sequence[Any], symbol: str
) -> tuple[list[float], int]:
    quantity = 0.0
    cost_basis = 0.0
    open_trade_pnl = 0.0
    completed: list[float] = []
    entry_reasons = {"BUY_SIGNAL"}
    exit_reasons = {"SELL_SIGNAL", "STOP_LOSS", "TAKE_PROFIT"}

    for index, event in enumerate(events):
        if not isinstance(event, Mapping) or event.get("event_type") != "SIMULATED_FILL":
            continue
        if event.get("symbol") != symbol or event.get("status") not in {"FILLED", "PARTIAL"}:
            continue
        fill_quantity = _finite_number(
            event.get("filled_quantity"), "event filled_quantity", minimum=0.0
        )
        if fill_quantity == 0:
            continue
        gross = _finite_number(event.get("gross_quote"), "event gross_quote", minimum=0.0)
        fee = _finite_number(event.get("fee_quote"), "event fee_quote", minimum=0.0)
        reason = event.get("reason")
        if reason in entry_reasons:
            if quantity > 0:
                raise MetricsInputError(
                    "Simulator events contain an additional BUY while a position is open."
                )
            reported_inventory = event.get("base_inventory_after")
            if reported_inventory is not None and _finite_number(
                reported_inventory,
                "event base_inventory_after",
                minimum=0.0,
            ) != fill_quantity:
                raise MetricsInputError(
                    f"Simulator event {index} inventory does not reconcile to its BUY fill."
                )
            quantity = fill_quantity
            cost_basis = gross + fee
            open_trade_pnl = 0.0
        elif reason in exit_reasons:
            if quantity <= 0:
                raise MetricsInputError(
                    f"Simulator event {index} sells inventory without a matching BUY."
                )
            if fill_quantity > quantity and not math.isclose(
                fill_quantity, quantity, rel_tol=1e-9, abs_tol=1e-12
            ):
                raise MetricsInputError(
                    f"Simulator event {index} sells more base than the open position."
                )
            filled = min(fill_quantity, quantity)
            allocated_cost = cost_basis * filled / quantity
            open_trade_pnl += gross - fee - allocated_cost
            quantity -= filled
            cost_basis -= allocated_cost
            reported_inventory = event.get("base_inventory_after")
            if reported_inventory is not None:
                reported_inventory = _finite_number(
                    reported_inventory,
                    "event base_inventory_after",
                    minimum=0.0,
                )
                if reported_inventory != quantity:
                    raise MetricsInputError(
                        f"Simulator event {index} inventory does not reconcile to its SELL fill."
                    )
            closed = quantity == 0.0
            if closed:
                completed.append(open_trade_pnl)
                quantity = 0.0
                cost_basis = 0.0
                open_trade_pnl = 0.0
        else:
            raise MetricsInputError(
                f"Simulator event {index} has an unsupported filled reason."
            )

    return completed, 1 if quantity > 0.0 else 0


def _calculate_metrics(
    *,
    initial_equity: float,
    sample_points: Sequence[Mapping[str, Any]],
    all_timestamps: Sequence[datetime],
    total_fees: float,
    turnover_quote: float,
    completed_trades: Sequence[float],
    open_trade_count: int,
    periods_per_year: float,
) -> dict[str, Any]:
    if not sample_points:
        raise MetricsInputError("At least one equity observation is required.")
    equities = [initial_equity] + [float(point["equity"]) for point in sample_points]
    if len(all_timestamps) != len(equities):
        raise MetricsInputError("Equity timestamps and values are not aligned.")
    if any(not math.isfinite(value) or value <= 0 for value in equities):
        raise MetricsInputError("All equity observations must be positive and finite.")

    final_equity = equities[-1]
    net_return = (final_equity / initial_equity - 1) * 100
    gross_return = ((final_equity + total_fees) / initial_equity - 1) * 100
    returns = [
        current / previous - 1
        for previous, current in zip(equities, equities[1:])
    ]
    if any(not math.isfinite(value) for value in returns):
        raise MetricsInputError("Equity returns must be finite.")

    drawdown = _drawdown_metrics(equities, all_timestamps)
    unavailable: dict[str, str] = {}
    annualized_volatility = None
    annualized_mean = None
    sharpe = None
    sortino = None
    if len(returns) < 2:
        reason = "At least two candle-period returns are required."
        unavailable.update(
            {
                "annualized_volatility_pct": reason,
                "sharpe_ratio": reason,
                "sortino_ratio": reason,
            }
        )
    else:
        mean_return = sum(returns) / len(returns)
        variance = sum((value - mean_return) ** 2 for value in returns) / (
            len(returns) - 1
        )
        periodic_volatility = math.sqrt(variance)
        annualized_mean = mean_return * periods_per_year * 100
        annualized_volatility = periodic_volatility * math.sqrt(periods_per_year) * 100
        if periodic_volatility > 0:
            sharpe = mean_return / periodic_volatility * math.sqrt(periods_per_year)
        else:
            unavailable["sharpe_ratio"] = (
                "Return volatility is zero; the ratio is undefined."
            )

        downside_squares = [
            min(value, 0.0) ** 2 for value in returns
        ]
        downside_deviation = math.sqrt(sum(downside_squares) / len(returns))
        if downside_deviation > 0:
            sortino = (
                mean_return / downside_deviation * math.sqrt(periods_per_year)
            )
        else:
            unavailable["sortino_ratio"] = (
                "There are no negative period returns; downside deviation is zero."
            )

    wins = [value for value in completed_trades if value > 0]
    losses = [value for value in completed_trades if value < 0]
    trade_count = len(completed_trades)
    win_rate = len(wins) / trade_count * 100 if trade_count else None
    average_win = sum(wins) / len(wins) if wins else None
    average_loss = sum(losses) / len(losses) if losses else None
    profit_factor = sum(wins) / abs(sum(losses)) if losses else None
    if not trade_count:
        unavailable["win_rate_pct"] = "No completed trades."
    if not wins:
        unavailable["average_win_quote"] = "No winning completed trades."
    if not losses:
        unavailable["average_loss_quote"] = "No losing completed trades."
        unavailable["profit_factor"] = (
            "Profit factor is undefined without losing completed trades."
        )

    exposures = []
    for point in sample_points:
        quantity = sum(
            _finite_number(value, "base inventory", minimum=0.0)
            for value in point["base_inventory"].values()
        )
        market_value = quantity * float(point["mark_price"])
        equity = float(point["equity"])
        exposures.append(market_value / equity if equity else 0.0)
    time_in_market = sum(value > 0 for value in exposures) / len(exposures) * 100

    return {
        "initial_equity_quote": initial_equity,
        "final_equity_quote": final_equity,
        "net_return_pct": net_return,
        "gross_return_before_fees_pct": gross_return,
        "max_drawdown_pct": drawdown["max_drawdown_pct"],
        "max_drawdown_quote": drawdown["max_drawdown_quote"],
        "max_drawdown_peak_timestamp": drawdown["peak_timestamp"],
        "max_drawdown_trough_timestamp": drawdown["trough_timestamp"],
        "max_drawdown_recovery_timestamp": drawdown["recovery_timestamp"],
        "max_drawdown_recovered": drawdown["recovered"],
        "max_drawdown_peak_to_trough_periods": drawdown["peak_to_trough_periods"],
        "max_drawdown_duration_periods": drawdown["duration_periods"],
        "max_drawdown_duration_seconds": drawdown["duration_seconds"],
        "annualized_mean_return_pct": annualized_mean,
        "annualized_volatility_pct": annualized_volatility,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "turnover_quote": turnover_quote,
        "turnover_ratio": turnover_quote / initial_equity,
        "total_fees_quote": total_fees,
        "average_exposure_pct": sum(exposures) / len(exposures) * 100,
        "maximum_exposure_pct": max(exposures) * 100,
        "time_in_market_pct": time_in_market,
        "trade_count": trade_count,
        "open_trade_count": open_trade_count,
        "win_rate_pct": win_rate,
        "average_win_quote": average_win,
        "average_loss_quote": average_loss,
        "profit_factor": profit_factor,
        "unavailable_reasons": unavailable,
    }


def _drawdown_metrics(
    equities: Sequence[float], timestamps: Sequence[datetime]
) -> dict[str, Any]:
    peak_value = equities[0]
    peak_index = 0
    worst_drawdown = 0.0
    worst_peak_value = peak_value
    worst_peak_index = 0
    trough_index = 0
    for index, value in enumerate(equities[1:], start=1):
        if value >= peak_value:
            peak_value = value
            peak_index = index
            continue
        drawdown = value / peak_value - 1
        if drawdown < worst_drawdown:
            worst_drawdown = drawdown
            worst_peak_value = peak_value
            worst_peak_index = peak_index
            trough_index = index

    if worst_drawdown == 0:
        return {
            "max_drawdown_pct": 0.0,
            "max_drawdown_quote": 0.0,
            "peak_timestamp": None,
            "trough_timestamp": None,
            "recovery_timestamp": None,
            "recovered": True,
            "peak_to_trough_periods": 0,
            "duration_periods": 0,
            "duration_seconds": 0.0,
        }

    recovery_index = next(
        (
            index
            for index in range(trough_index + 1, len(equities))
            if equities[index] >= worst_peak_value
        ),
        None,
    )
    end_index = recovery_index if recovery_index is not None else len(equities) - 1
    duration_seconds = (timestamps[end_index] - timestamps[worst_peak_index]).total_seconds()
    return {
        "max_drawdown_pct": worst_drawdown * 100,
        "max_drawdown_quote": worst_peak_value - equities[trough_index],
        "peak_timestamp": _format_timestamp(timestamps[worst_peak_index]),
        "trough_timestamp": _format_timestamp(timestamps[trough_index]),
        "recovery_timestamp": (
            _format_timestamp(timestamps[recovery_index])
            if recovery_index is not None
            else None
        ),
        "recovered": recovery_index is not None,
        "peak_to_trough_periods": trough_index - worst_peak_index,
        "duration_periods": end_index - worst_peak_index,
        "duration_seconds": duration_seconds,
    }


def _buy_and_hold_points(
    *,
    historical_data: HistoricalOHLCV,
    sample_points: Sequence[Mapping[str, Any]],
    initial_capital: float,
    assumptions: Mapping[str, float],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    impact_rate = (
        assumptions["spread_bps"] / 2 + assumptions["slippage_bps"]
    ) / 10_000
    candles = historical_data.candles
    quantity = 0.0
    gross = 0.0
    fees = 0.0
    cash = initial_capital
    if len(candles) > 1:
        entry_row = candles.iloc[1]
        previous_volume = _finite_number(
            candles.iloc[0]["volume"], "preceding candle volume", minimum=0.0
        )
        entry_open = _finite_number(entry_row["open"], "buy-and-hold entry open")
        buy_price = _finite_number(
            entry_open * (1 + impact_rate),
            "buy-and-hold entry price",
        )
        if buy_price <= 0:
            raise MetricsInputError("Buy-and-hold entry price must be positive.")
        gross_budget = initial_capital / (1 + assumptions["taker_fee_rate"])
        requested_quantity = gross_budget / buy_price
        volume_cap = (
            previous_volume * assumptions["max_participation_fraction"]
        )
        quantity = min(requested_quantity, volume_cap)
        gross = quantity * buy_price
        fees = gross * assumptions["taker_fee_rate"]
        cash = initial_capital - gross - fees
        if not all(math.isfinite(value) for value in (quantity, gross, fees, cash)):
            raise MetricsInputError("Buy-and-hold baseline calculations are not finite.")
        if cash < -1e-8:
            raise MetricsInputError("Buy-and-hold baseline produced negative cash.")
        cash = max(0.0, cash)

    points = []
    for index, point in enumerate(sample_points):
        mark_price = float(point["mark_price"])
        point_quantity = quantity if index > 0 else 0.0
        point_cash = cash if index > 0 else initial_capital
        equity = point_cash + point_quantity * mark_price
        if not math.isfinite(equity) or equity <= 0:
            raise MetricsInputError("Buy-and-hold baseline equity is invalid.")
        points.append(
            {
                "timestamp": point["timestamp"],
                "mark_price": mark_price,
                "equity": equity,
                "quote_cash": point_cash,
                "base_inventory": (
                    {historical_data.symbol: point_quantity}
                    if point_quantity > 0
                    else {}
                ),
            }
        )
    return points, {"quantity": quantity, "fees": fees, "turnover": gross}


def _finite_number(
    value: Any,
    label: str,
    *,
    minimum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetricsInputError(f"{label} must be a finite number.")
    try:
        number = float(value)
    except (OverflowError, ValueError) as error:
        raise MetricsInputError(f"{label} must be a finite number.") from error
    if not math.isfinite(number):
        raise MetricsInputError(f"{label} must be a finite number.")
    if minimum is not None and number < minimum:
        raise MetricsInputError(f"{label} must be at least {minimum}.")
    return number


def _parse_timestamp(value: Any, label: str) -> datetime:
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    try:
        parsed = (
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            if isinstance(value, str)
            else value
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise MetricsInputError(f"{label} is not a valid timestamp.") from error
    if not isinstance(parsed, datetime) or parsed.tzinfo is None:
        raise MetricsInputError(f"{label} must be timezone-aware.")
    return parsed.astimezone(timezone.utc)


def _format_timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _format_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:.8g}"
    return str(value)


def _format_metric(key: str, value: Any) -> str:
    if key.endswith("_pct"):
        return f"{float(value):.4f}%"
    if key in {"turnover_ratio", "profit_factor", "sharpe_ratio", "sortino_ratio"}:
        return f"{float(value):.4f}"
    if key.endswith("_periods"):
        return f"{int(value)} periods"
    return _format_value(value)
