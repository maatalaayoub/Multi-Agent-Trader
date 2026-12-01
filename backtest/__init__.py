"""Offline-only backtesting utilities."""

from .data import (
    CandleGap,
    HistoricalDataError,
    HistoricalOHLCV,
    load_ohlcv_csv,
)
from .decisions import (
    DecisionProvider,
    DecisionValidationError,
    TimestampedDecisionProvider,
)
from .metrics import (
    MetricsInputError,
    build_performance_report,
    render_performance_report_markdown,
    write_performance_report,
)
from .replay import ReplayInputError, replay_market_snapshots
from .simulator import (
    SimulatedSpotBroker,
    SimulationInputError,
    SpotSimulationConfig,
)

__all__ = [
    "CandleGap",
    "DecisionProvider",
    "DecisionValidationError",
    "HistoricalDataError",
    "HistoricalOHLCV",
    "MetricsInputError",
    "ReplayInputError",
    "SimulatedSpotBroker",
    "SimulationInputError",
    "SpotSimulationConfig",
    "TimestampedDecisionProvider",
    "build_performance_report",
    "load_ohlcv_csv",
    "replay_market_snapshots",
    "render_performance_report_markdown",
    "write_performance_report",
]
