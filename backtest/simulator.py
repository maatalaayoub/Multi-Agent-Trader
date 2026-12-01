"""Deterministic offline Spot broker simulation for local historical replay."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .baselines import DeterministicTechnicalBaselineProvider
from .data import HistoricalOHLCV
from .decisions import TimestampedDecisionProvider
from .replay import ReplayInputError, replay_market_snapshots


_MAX_CAPITAL = 1_000_000_000_000.0
_MAX_FEE_RATE = 0.10
_MAX_COST_BPS = 1_000.0


class SimulationInputError(ValueError):
    """Raised when simulator configuration, replay data, or decisions are invalid."""


@dataclass(frozen=True)
class SpotSimulationConfig:
    """Explicit cash and order-size assumptions for one offline Spot replay.

    Defaults model a 0.1% taker fee, a 10 bps full spread, 5 bps adverse
    slippage per fill, and a 10% maximum share of the preceding candle's
    reported volume as a pre-open estimate.
    """

    initial_capital: float
    quote_order_size: float
    taker_fee_rate: float = 0.001
    spread_bps: float = 10.0
    slippage_bps: float = 5.0
    max_participation_fraction: float = 0.10

    def __post_init__(self) -> None:
        initial_capital = _config_number(
            self.initial_capital,
            "initial_capital",
            minimum=0.0,
            maximum=_MAX_CAPITAL,
            minimum_inclusive=False,
        )
        quote_order_size = _config_number(
            self.quote_order_size,
            "quote_order_size",
            minimum=0.0,
            maximum=_MAX_CAPITAL,
            minimum_inclusive=False,
        )
        if quote_order_size > initial_capital:
            raise SimulationInputError(
                "quote_order_size cannot exceed initial_capital."
            )
        fee_rate = _config_number(
            self.taker_fee_rate,
            "taker_fee_rate",
            minimum=0.0,
            maximum=_MAX_FEE_RATE,
        )
        spread_bps = _config_number(
            self.spread_bps,
            "spread_bps",
            minimum=0.0,
            maximum=_MAX_COST_BPS,
        )
        slippage_bps = _config_number(
            self.slippage_bps,
            "slippage_bps",
            minimum=0.0,
            maximum=_MAX_COST_BPS,
        )
        participation = _config_number(
            self.max_participation_fraction,
            "max_participation_fraction",
            minimum=0.0,
            maximum=1.0,
            minimum_inclusive=False,
        )
        adverse_bps = spread_bps / 2 + slippage_bps
        if adverse_bps >= 10_000:
            raise SimulationInputError(
                "Combined spread and slippage must leave a positive sell price."
            )

        object.__setattr__(self, "initial_capital", initial_capital)
        object.__setattr__(self, "quote_order_size", quote_order_size)
        object.__setattr__(self, "taker_fee_rate", fee_rate)
        object.__setattr__(self, "spread_bps", spread_bps)
        object.__setattr__(self, "slippage_bps", slippage_bps)
        object.__setattr__(self, "max_participation_fraction", participation)


@dataclass
class _Position:
    symbol: str
    quantity: float
    cost_basis_quote: float
    entry_price: float
    entry_bar_open_timestamp: str
    entry_decision_timestamp: str
    stop_loss: float | None
    take_profit: float | None
    pending_exit_reason: str | None = None


class SimulatedSpotBroker:
    """Run one local OHLCV series through an isolated simulated Spot account.

    Each BUY spends the configured quote notional. Each SELL attempts to
    liquidate the available base inventory. Only one long position per symbol
    is allowed. No production execution code is imported or called.
    """

    def __init__(self, config: SpotSimulationConfig) -> None:
        if not isinstance(config, SpotSimulationConfig):
            raise SimulationInputError(
                "config must be a SpotSimulationConfig with explicit capital."
            )
        self.config = config
        self._has_run = False
        self._cash = config.initial_capital
        self._inventory: dict[str, float] = {}
        self._positions: dict[str, _Position] = {}
        self._fees_paid = 0.0
        self._realized_pnl = 0.0
        self._events: list[dict[str, Any]] = []
        self._equity_curve: list[dict[str, Any]] = []

    def run(
        self,
        historical_data: HistoricalOHLCV,
        decision_provider: (
            TimestampedDecisionProvider
            | DeterministicTechnicalBaselineProvider
        ),
    ) -> dict[str, Any]:
        """Replay decisions at candle closes and execute them no earlier than
        the following candle open.

        One broker instance is single-use so that repeated runs cannot
        accidentally share or compound prior account state.
        """
        if self._has_run:
            raise SimulationInputError("A simulated broker instance can run only once.")
        if not isinstance(historical_data, HistoricalOHLCV):
            raise SimulationInputError(
                "historical_data must be a validated HistoricalOHLCV object."
            )
        if type(decision_provider) not in {
            TimestampedDecisionProvider,
            DeterministicTechnicalBaselineProvider,
        }:
            raise SimulationInputError(
                "decision_provider must be a local TimestampedDecisionProvider "
                "or DeterministicTechnicalBaselineProvider."
            )
        if decision_provider.symbol != historical_data.symbol:
            raise SimulationInputError(
                "Decision provider symbol does not match historical data."
            )
        if decision_provider.timeframe != historical_data.timeframe:
            raise SimulationInputError(
                "Decision provider timeframe does not match historical data."
            )

        base_currency, quote_currency = _spot_pair(historical_data.symbol)
        try:
            snapshots = list(replay_market_snapshots(historical_data))
        except ReplayInputError as error:
            raise SimulationInputError(
                f"Historical replay input is invalid: {error}"
            ) from error
        rows = list(historical_data.candles.iterrows())
        if len(rows) != len(snapshots):
            raise SimulationInputError(
                "Replay snapshots do not align with the historical candle rows."
            )

        self._has_run = True
        pending_order: dict[str, Any] | None = None
        for index, (snapshot, (_, row)) in enumerate(zip(snapshots, rows)):
            event_start = len(self._events)
            bar = {
                "open_timestamp": snapshot["candle_open_timestamp"],
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
            }
            previous_volume = (
                float(rows[index - 1][1]["volume"]) if index > 0 else 0.0
            )
            volume_remaining = (
                previous_volume * self.config.max_participation_fraction
            )
            _ensure_finite(volume_remaining, "estimated participation volume")

            position_at_open = self._positions.get(historical_data.symbol)
            if position_at_open is not None:
                volume_remaining = self._process_open_protection(
                    position_at_open, bar, volume_remaining
                )

            if pending_order is not None:
                position = self._positions.get(historical_data.symbol)
                if position is not None and position.pending_exit_reason is not None:
                    self._record_order(
                        reason=f"{pending_order['signal']}_SIGNAL",
                        status="REJECTED",
                        symbol=historical_data.symbol,
                        decision_timestamp=pending_order["decision_timestamp"],
                        bar=bar,
                        requested_quantity=0.0,
                        filled_quantity=0.0,
                        reference_price=bar["open"],
                        fill_price=None,
                        fee_quote=0.0,
                        detail="A protective exit is already pending.",
                        remainder_action="cancelled",
                    )
                elif pending_order["signal"] == "BUY":
                    volume_remaining = self._execute_buy(
                        historical_data.symbol,
                        quote_currency,
                        pending_order,
                        bar,
                        volume_remaining,
                    )
                else:
                    volume_remaining = self._execute_sell_signal(
                        historical_data.symbol,
                        pending_order,
                        bar,
                        volume_remaining,
                    )
                pending_order = None

            position_after_open = self._positions.get(historical_data.symbol)
            if position_after_open is not None and position_at_open is None:
                volume_remaining = self._process_open_protection(
                    position_after_open, bar, volume_remaining
                )

            position = self._positions.get(historical_data.symbol)
            if position is not None:
                volume_remaining = self._process_range_protection(
                    position, bar, volume_remaining
                )

            self._mark_to_market(
                historical_data.symbol,
                bar["close"],
                snapshot["decision_timestamp"],
            )

            if (
                type(decision_provider) is DeterministicTechnicalBaselineProvider
                and decision_provider.evaluation_start is not None
                and snapshot["decision_timestamp"]
                < decision_provider.evaluation_start
            ):
                continue

            position = self._positions.get(historical_data.symbol)
            protective_exit_closed_this_bar = any(
                event.get("event_type") == "SIMULATED_FILL"
                and event.get("reason") in {"STOP_LOSS", "TAKE_PROFIT"}
                and event.get("bar_open_timestamp") == bar["open_timestamp"]
                and event.get("filled_quantity", 0.0) > 0.0
                and event.get("base_inventory_after") == 0.0
                for event in self._events[event_start:]
            )
            if type(decision_provider) is DeterministicTechnicalBaselineProvider:
                broker_state = MappingProxyType(
                    {
                        "symbol": historical_data.symbol,
                        "base_inventory": self._inventory.get(
                            historical_data.symbol, 0.0
                        ),
                        "protective_exit_pending": (
                            position is not None
                            and position.pending_exit_reason is not None
                        ),
                        "protective_exit_reason": (
                            position.pending_exit_reason
                            if position is not None
                            else None
                        ),
                        "protective_exit_closed_this_bar": (
                            protective_exit_closed_this_bar
                        ),
                    }
                )
                raw_decision = decision_provider.decision_for(
                    snapshot,
                    broker_state,
                )
            else:
                raw_decision = decision_provider.decision_for(snapshot)
            decision = _validate_provider_decision(
                raw_decision,
                snapshot,
            )
            signal = decision["signal"]
            outcome = "HOLD"
            detail = None
            position = self._positions.get(historical_data.symbol)
            if signal != "HOLD":
                if position is not None and position.pending_exit_reason is not None:
                    outcome = "IGNORED_EXIT_PENDING"
                    detail = "A protective exit is already pending."
                elif signal == "BUY" and position is not None:
                    outcome = "IGNORED_OPEN_POSITION"
                    detail = "A long position is already open for this symbol."
                elif index == len(snapshots) - 1:
                    outcome = "NO_NEXT_CANDLE"
                    detail = "No following candle is available for next-open execution."
                else:
                    outcome = "QUEUED_NEXT_OPEN"
                    pending_order = {
                        "signal": signal,
                        "decision_timestamp": snapshot["decision_timestamp"],
                        "stop_loss": decision["stop_loss"],
                        "take_profit": decision["take_profit"],
                        "risk_levels_ignored": decision["risk_levels_ignored"],
                    }

            self._events.append(
                {
                    "event_type": "DECISION",
                    "symbol": historical_data.symbol,
                    "timeframe": historical_data.timeframe,
                    "decision_timestamp": snapshot["decision_timestamp"],
                    "signal": signal,
                    "outcome": outcome,
                    "detail": detail,
                    "risk_levels_ignored": decision["risk_levels_ignored"],
                }
            )

        final_mark = self._equity_curve[-1]
        return {
            "symbol": historical_data.symbol,
            "timeframe": historical_data.timeframe,
            "base_currency": base_currency,
            "quote_currency": quote_currency,
            "initial_capital": self.config.initial_capital,
            "final_mark_price": final_mark["mark_price"],
            "assumptions": {
                "quote_order_size": self.config.quote_order_size,
                "taker_fee_rate": self.config.taker_fee_rate,
                "spread_bps": self.config.spread_bps,
                "slippage_bps": self.config.slippage_bps,
                "max_participation_fraction": (
                    self.config.max_participation_fraction
                ),
                "signal_fill_timing": "next_candle_open",
                "participation_volume_reference": "previous_completed_candle",
            },
            "quote_cash": self._cash,
            "base_inventory": dict(self._inventory),
            "open_positions": {
                symbol: _position_summary(position)
                for symbol, position in self._positions.items()
            },
            "fees_paid": self._fees_paid,
            "realized_pnl": self._realized_pnl,
            "unrealized_pnl": final_mark["unrealized_pnl"],
            "marked_equity": final_mark["marked_equity"],
            "total_pnl": final_mark["marked_equity"] - self.config.initial_capital,
            "equity_curve": list(self._equity_curve),
            "events": list(self._events),
        }

    def _execute_buy(
        self,
        symbol: str,
        quote_currency: str,
        decision: dict[str, Any],
        bar: dict[str, Any],
        volume_remaining: float,
    ) -> float:
        if symbol in self._positions:
            self._record_order(
                reason="BUY_SIGNAL",
                status="REJECTED",
                symbol=symbol,
                decision_timestamp=decision["decision_timestamp"],
                bar=bar,
                requested_quantity=0.0,
                filled_quantity=0.0,
                reference_price=bar["open"],
                fill_price=None,
                fee_quote=0.0,
                detail="A long position is already open for this symbol.",
                remainder_action="cancelled",
            )
            return volume_remaining

        fill_price = self._market_price(bar["open"], "BUY")
        requested_quantity = self.config.quote_order_size / fill_price
        _ensure_finite(requested_quantity, "requested BUY quantity")
        if requested_quantity <= 0:
            raise SimulationInputError("Calculated BUY quantity must be positive.")
        filled_quantity = min(requested_quantity, volume_remaining)
        if filled_quantity <= 0:
            self._record_order(
                reason="BUY_SIGNAL",
                status="REJECTED",
                symbol=symbol,
                decision_timestamp=decision["decision_timestamp"],
                bar=bar,
                requested_quantity=requested_quantity,
                filled_quantity=0.0,
                reference_price=bar["open"],
                fill_price=None,
                fee_quote=0.0,
                detail="No candle volume was available within the participation cap.",
                remainder_action="cancelled",
            )
            return volume_remaining

        gross_quote = filled_quantity * fill_price
        fee_quote = gross_quote * self.config.taker_fee_rate
        total_cost = gross_quote + fee_quote
        for value, label in (
            (gross_quote, "BUY notional"),
            (fee_quote, "BUY fee"),
            (total_cost, "BUY total cost"),
        ):
            _ensure_finite(value, label)
        if total_cost > self._cash:
            self._record_order(
                reason="BUY_SIGNAL",
                status="REJECTED",
                symbol=symbol,
                decision_timestamp=decision["decision_timestamp"],
                bar=bar,
                requested_quantity=requested_quantity,
                filled_quantity=0.0,
                reference_price=bar["open"],
                fill_price=None,
                fee_quote=0.0,
                detail=f"Insufficient {quote_currency} cash for fill and fee.",
                remainder_action="cancelled",
            )
            return volume_remaining

        self._cash -= total_cost
        self._fees_paid += fee_quote
        _ensure_finite(self._fees_paid, "fees paid")
        self._inventory[symbol] = filled_quantity
        self._positions[symbol] = _Position(
            symbol=symbol,
            quantity=filled_quantity,
            cost_basis_quote=total_cost,
            entry_price=fill_price,
            entry_bar_open_timestamp=bar["open_timestamp"],
            entry_decision_timestamp=decision["decision_timestamp"],
            stop_loss=decision["stop_loss"],
            take_profit=decision["take_profit"],
        )
        _ensure_finite(self._cash, "quote cash")
        self._record_order(
            reason="BUY_SIGNAL",
            status=(
                "FILLED"
                if filled_quantity >= requested_quantity
                else "PARTIAL"
            ),
            symbol=symbol,
            decision_timestamp=decision["decision_timestamp"],
            bar=bar,
            requested_quantity=requested_quantity,
            filled_quantity=filled_quantity,
            reference_price=bar["open"],
            fill_price=fill_price,
            fee_quote=fee_quote,
            detail=None,
            remainder_action="cancelled",
        )
        return max(0.0, volume_remaining - filled_quantity)

    def _execute_sell_signal(
        self,
        symbol: str,
        decision: dict[str, Any],
        bar: dict[str, Any],
        volume_remaining: float,
    ) -> float:
        position = self._positions.get(symbol)
        if position is None or position.quantity <= 0:
            self._record_order(
                reason="SELL_SIGNAL",
                status="REJECTED",
                symbol=symbol,
                decision_timestamp=decision["decision_timestamp"],
                bar=bar,
                requested_quantity=0.0,
                filled_quantity=0.0,
                reference_price=bar["open"],
                fill_price=None,
                fee_quote=0.0,
                detail="SELL requires existing Spot base inventory; shorting is disabled.",
                remainder_action="cancelled",
            )
            return volume_remaining

        requested_quantity = position.quantity
        filled_quantity = min(requested_quantity, volume_remaining)
        if filled_quantity <= 0:
            self._record_order(
                reason="SELL_SIGNAL",
                status="REJECTED",
                symbol=symbol,
                decision_timestamp=decision["decision_timestamp"],
                bar=bar,
                requested_quantity=requested_quantity,
                filled_quantity=0.0,
                reference_price=bar["open"],
                fill_price=None,
                fee_quote=0.0,
                detail="No candle volume was available within the participation cap.",
                remainder_action="cancelled",
            )
            return volume_remaining

        fill_price = self._market_price(bar["open"], "SELL")
        fee_quote = self._apply_sell_fill(position, filled_quantity, fill_price)
        self._record_order(
            reason="SELL_SIGNAL",
            status=(
                "FILLED"
                if filled_quantity >= requested_quantity
                else "PARTIAL"
            ),
            symbol=symbol,
            decision_timestamp=decision["decision_timestamp"],
            bar=bar,
            requested_quantity=requested_quantity,
            filled_quantity=filled_quantity,
            reference_price=bar["open"],
            fill_price=fill_price,
            fee_quote=fee_quote,
            detail=None,
            remainder_action="cancelled",
        )
        return max(0.0, volume_remaining - filled_quantity)

    def _process_open_protection(
        self,
        position: _Position,
        bar: dict[str, Any],
        volume_remaining: float,
    ) -> float:
        if position.pending_exit_reason == "STOP_LOSS":
            return self._protective_sell(
                position,
                reason="STOP_LOSS",
                reference_price=bar["open"],
                bar=bar,
                volume_remaining=volume_remaining,
                fill_timing="bar_open",
            )
        if position.stop_loss is None or position.take_profit is None:
            return volume_remaining

        if bar["open"] <= position.stop_loss:
            return self._protective_sell(
                position,
                reason="STOP_LOSS",
                reference_price=bar["open"],
                bar=bar,
                volume_remaining=volume_remaining,
                fill_timing="bar_open_gap",
            )
        if bar["open"] >= position.take_profit:
            return self._protective_sell(
                position,
                reason="TAKE_PROFIT",
                reference_price=position.take_profit,
                bar=bar,
                volume_remaining=volume_remaining,
                fill_timing="bar_open_gap",
            )
        return volume_remaining

    def _process_range_protection(
        self,
        position: _Position,
        bar: dict[str, Any],
        volume_remaining: float,
    ) -> float:
        if position.stop_loss is None or position.take_profit is None:
            return volume_remaining
        if position.pending_exit_reason == "STOP_LOSS":
            return volume_remaining

        stop_hit = bar["low"] <= position.stop_loss
        target_hit = bar["high"] >= position.take_profit
        if stop_hit:
            return self._protective_sell(
                position,
                reason="STOP_LOSS",
                reference_price=position.stop_loss,
                bar=bar,
                volume_remaining=volume_remaining,
                fill_timing="intrabar_range",
            )
        if target_hit:
            return self._protective_sell(
                position,
                reason="TAKE_PROFIT",
                reference_price=position.take_profit,
                bar=bar,
                volume_remaining=volume_remaining,
                fill_timing="intrabar_range",
            )
        return volume_remaining

    def _protective_sell(
        self,
        position: _Position,
        *,
        reason: str,
        reference_price: float,
        bar: dict[str, Any],
        volume_remaining: float,
        fill_timing: str,
    ) -> float:
        requested_quantity = position.quantity
        filled_quantity = min(requested_quantity, volume_remaining)
        fill_price = self._market_price(reference_price, "SELL")
        if filled_quantity <= 0:
            position.pending_exit_reason = reason
            self._record_order(
                reason=reason,
                status="REJECTED",
                symbol=position.symbol,
                decision_timestamp=position.entry_decision_timestamp,
                bar=bar,
                requested_quantity=requested_quantity,
                filled_quantity=0.0,
                reference_price=reference_price,
                fill_price=None,
                fee_quote=0.0,
                detail="Protective exit remains pending; candle participation was exhausted.",
                remainder_action="remains_pending",
                fill_timing=fill_timing,
            )
            return volume_remaining

        fee_quote = self._apply_sell_fill(position, filled_quantity, fill_price)
        remaining_position = self._positions.get(position.symbol)
        status = (
            "FILLED"
            if remaining_position is None
            else "PARTIAL"
        )
        if remaining_position is not None:
            remaining_position.pending_exit_reason = reason
        self._record_order(
            reason=reason,
            status=status,
            symbol=position.symbol,
            decision_timestamp=position.entry_decision_timestamp,
            bar=bar,
            requested_quantity=requested_quantity,
            filled_quantity=filled_quantity,
            reference_price=reference_price,
            fill_price=fill_price,
            fee_quote=fee_quote,
            detail=None,
            remainder_action=(
                "remains_pending" if remaining_position is not None else None
            ),
            fill_timing=fill_timing,
        )
        return max(0.0, volume_remaining - filled_quantity)

    def _apply_sell_fill(
        self, position: _Position, quantity: float, fill_price: float
    ) -> float:
        gross_quote = quantity * fill_price
        fee_quote = gross_quote * self.config.taker_fee_rate
        allocated_cost = position.cost_basis_quote * (
            quantity / position.quantity
        )
        proceeds = gross_quote - fee_quote
        realized = proceeds - allocated_cost
        for value, label in (
            (gross_quote, "SELL notional"),
            (fee_quote, "SELL fee"),
            (allocated_cost, "allocated cost basis"),
            (proceeds, "SELL proceeds"),
            (realized, "realized P&L"),
        ):
            _ensure_finite(value, label)

        self._cash += proceeds
        self._fees_paid += fee_quote
        self._realized_pnl += realized
        remaining_quantity = position.quantity - quantity
        if quantity >= position.quantity:
            self._positions.pop(position.symbol, None)
            self._inventory.pop(position.symbol, None)
        else:
            position.quantity = remaining_quantity
            position.cost_basis_quote -= allocated_cost
            self._inventory[position.symbol] = remaining_quantity
        _ensure_finite(self._cash, "quote cash")
        _ensure_finite(self._fees_paid, "fees paid")
        _ensure_finite(self._realized_pnl, "realized P&L")
        return fee_quote

    def _market_price(self, reference_price: float, side: str) -> float:
        adverse_bps = self.config.spread_bps / 2 + self.config.slippage_bps
        adjustment = adverse_bps / 10_000
        factor = 1 + adjustment if side == "BUY" else 1 - adjustment
        fill_price = reference_price * factor
        _ensure_finite(fill_price, f"{side} fill price")
        if fill_price <= 0:
            raise SimulationInputError("Calculated fill price must be positive.")
        return fill_price

    def _record_order(
        self,
        *,
        reason: str,
        status: str,
        symbol: str,
        decision_timestamp: str,
        bar: dict[str, Any],
        requested_quantity: float,
        filled_quantity: float,
        reference_price: float,
        fill_price: float | None,
        fee_quote: float,
        detail: str | None,
        remainder_action: str | None,
        fill_timing: str = "bar_open",
    ) -> None:
        unfilled_quantity = max(0.0, requested_quantity - filled_quantity)
        self._events.append(
            {
                "event_type": "SIMULATED_FILL",
                "reason": reason,
                "status": status,
                "symbol": symbol,
                "decision_timestamp": decision_timestamp,
                "bar_open_timestamp": bar["open_timestamp"],
                "fill_timing": fill_timing,
                "requested_quantity": requested_quantity,
                "filled_quantity": filled_quantity,
                "unfilled_quantity": unfilled_quantity,
                "remainder_action": remainder_action,
                "reference_price": reference_price,
                "fill_price": fill_price,
                "gross_quote": (
                    filled_quantity * fill_price if fill_price is not None else 0.0
                ),
                "fee_quote": fee_quote,
                "quote_cash_after": self._cash,
                "base_inventory_after": self._inventory.get(symbol, 0.0),
                "detail": detail,
            }
        )

    def _mark_to_market(
        self, symbol: str, close_price: float, decision_timestamp: str
    ) -> dict[str, float]:
        position = self._positions.get(symbol)
        inventory = position.quantity if position is not None else 0.0
        market_value = inventory * close_price
        cost_basis = position.cost_basis_quote if position is not None else 0.0
        unrealized_pnl = market_value - cost_basis
        equity = self._cash + market_value
        for value, label in (
            (market_value, "marked inventory value"),
            (unrealized_pnl, "unrealized P&L"),
            (equity, "marked equity"),
        ):
            _ensure_finite(value, label)
        self._equity_curve.append(
            {
                "decision_timestamp": decision_timestamp,
                "mark_price": close_price,
                "quote_cash": self._cash,
                "base_inventory": {symbol: inventory} if inventory > 0 else {},
                "fees_paid": self._fees_paid,
                "realized_pnl": self._realized_pnl,
                "unrealized_pnl": unrealized_pnl,
                "marked_equity": equity,
            }
        )
        return {
            "mark_price": close_price,
            "unrealized_pnl": unrealized_pnl,
            "marked_equity": equity,
        }


def _validate_provider_decision(
    raw_decision: Any, snapshot: Mapping[str, Any]
) -> dict[str, Any]:
    if not isinstance(raw_decision, Mapping):
        raise SimulationInputError("Decision provider must return an object.")
    for field in ("symbol", "timeframe", "decision_timestamp"):
        if raw_decision.get(field) != snapshot.get(field):
            raise SimulationInputError(
                f"Decision provider result {field} does not match the replay snapshot."
            )
    signal = raw_decision.get("signal")
    if not isinstance(signal, str) or signal not in {"BUY", "SELL", "HOLD"}:
        raise SimulationInputError("Decision provider returned an invalid signal.")
    decision_status = raw_decision.get("decision_status")
    if decision_status not in (None, "matched", "missing"):
        raise SimulationInputError("Decision provider returned an invalid decision_status.")
    if decision_status == "missing" and signal != "HOLD":
        raise SimulationInputError("A missing decision must fail closed as HOLD.")

    if "confidence" in raw_decision:
        confidence = raw_decision["confidence"]
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, int)
            or not 0 <= confidence <= 100
        ):
            raise SimulationInputError(
                "Decision confidence must be an integer from 0 to 100."
            )

    levels: dict[str, float] | None = None
    if "risk_levels" in raw_decision:
        levels = _validate_risk_levels(raw_decision["risk_levels"], signal)

    return {
        "signal": signal,
        "decision_timestamp": snapshot["decision_timestamp"],
        "stop_loss": levels.get("stop_loss") if levels is not None else None,
        "take_profit": levels.get("take_profit") if levels is not None else None,
        "risk_levels_ignored": signal == "SELL" and levels is not None,
    }


def _validate_risk_levels(
    raw_levels: Any, signal: str
) -> dict[str, float | None]:
    if not isinstance(raw_levels, Mapping):
        raise SimulationInputError("risk_levels must be an object.")
    required = {"suggested_entry", "stop_loss", "take_profit"}
    if set(raw_levels) != required:
        raise SimulationInputError(
            "risk_levels must contain suggested_entry, stop_loss, and take_profit."
        )

    levels: dict[str, float | None] = {}
    for name in ("suggested_entry", "stop_loss", "take_profit"):
        value = raw_levels[name]
        if signal == "HOLD" and value is None:
            levels[name] = None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SimulationInputError(
                f"risk_levels.{name} must be a positive finite number."
            )
        try:
            number = float(value)
        except (OverflowError, ValueError) as error:
            raise SimulationInputError(
                f"risk_levels.{name} must be a positive finite number."
            ) from error
        if not math.isfinite(number) or number <= 0:
            raise SimulationInputError(
                f"risk_levels.{name} must be a positive finite number."
            )
        levels[name] = number

    if signal == "HOLD":
        if any(value is not None for value in levels.values()):
            raise SimulationInputError("HOLD risk_levels must all be null.")
        return levels

    entry = levels["suggested_entry"]
    stop = levels["stop_loss"]
    target = levels["take_profit"]
    if entry is None or stop is None or target is None:
        raise SimulationInputError(
            f"{signal} risk_levels must all be positive finite numbers."
        )
    if signal == "BUY" and not stop < entry < target:
        raise SimulationInputError(
            "BUY risk_levels must satisfy stop_loss < suggested_entry < take_profit."
        )
    if signal == "SELL" and not target < entry < stop:
        raise SimulationInputError(
            "SELL risk_levels must satisfy take_profit < suggested_entry < stop_loss."
        )
    return levels


def _config_number(
    value: Any,
    name: str,
    *,
    minimum: float,
    maximum: float,
    minimum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SimulationInputError(f"{name} must be a finite number.")
    try:
        number = float(value)
    except (OverflowError, ValueError) as error:
        raise SimulationInputError(f"{name} must be a finite number.") from error
    if not math.isfinite(number):
        raise SimulationInputError(f"{name} must be a finite number.")
    below_minimum = number < minimum if minimum_inclusive else number <= minimum
    if below_minimum or number > maximum:
        left = "[" if minimum_inclusive else "("
        raise SimulationInputError(
            f"{name} must be in the range {left}{minimum}, {maximum}]."
        )
    return number


def _spot_pair(symbol: str) -> tuple[str, str]:
    parts = symbol.split("/")
    if (
        len(parts) != 2
        or not parts[0]
        or not parts[1]
        or ":" in symbol
        or symbol != symbol.strip()
        or any(part != part.strip() or any(char.isspace() for char in part) for part in parts)
    ):
        raise SimulationInputError(
            "Simulator supports Spot symbols in BASE/QUOTE form only."
        )
    return parts[0], parts[1]


def _ensure_finite(value: float, label: str) -> None:
    if not math.isfinite(value):
        raise SimulationInputError(f"Calculated {label} is not finite.")


def _position_summary(position: _Position) -> dict[str, Any]:
    return {
        "quantity": position.quantity,
        "cost_basis_quote": position.cost_basis_quote,
        "entry_price": position.entry_price,
        "entry_bar_open_timestamp": position.entry_bar_open_timestamp,
        "entry_decision_timestamp": position.entry_decision_timestamp,
        "stop_loss": position.stop_loss,
        "take_profit": position.take_profit,
        "pending_exit_reason": position.pending_exit_reason,
    }
