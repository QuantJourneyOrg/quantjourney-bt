"""Deterministic portfolio accounting for simulated fills and target weights.

The stateful :class:`PortfolioLedger` is used by event-driven order
simulation. ``build_weight_ledger`` preserves the existing vectorized
target-weight accounting convention while publishing the same result schema.

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd

from backtester.execution.contract_spec import AssetClass, ContractSpec
from backtester.execution.order_types import Fill, OrderSide
from backtester.portfolio.weight_cost import (
    FixedBpsWeightCostModel,
    WeightCostBreakdown,
    WeightCostModel,
    solve_recursive_weight_costs,
)

ContractSpecResolver = Callable[[str], ContractSpec]


@dataclass(frozen=True)
class PortfolioSnapshot:
    """Immutable pre-trade view of the simulated portfolio."""

    cash: float
    nav: float
    positions: Mapping[str, float]
    prices: Mapping[str, float | None]
    margin_used: float
    buying_power: float


@dataclass(frozen=True)
class FillAccounting:
    """Accounting values produced while applying one fill."""

    trade_notional: float
    transaction_cash_value: float
    signed_quantity: float
    previous_position: float
    new_position: float


@dataclass(frozen=True)
class LedgerResult:
    """Common accounting result returned by every simulation mode."""

    nav: pd.Series
    cash: pd.Series
    positions: pd.DataFrame
    position_values: pd.DataFrame
    weights: pd.DataFrame
    book_weights: pd.DataFrame
    exposure_values: pd.DataFrame
    exposure_weights: pd.DataFrame
    returns: pd.Series
    margin_by_instrument: pd.DataFrame
    margin_used: pd.Series
    buying_power: pd.Series
    average_entry_price: Mapping[str, float | None] = field(default_factory=dict)
    average_entry_price_history: pd.DataFrame | None = None
    funding_profile: Mapping[str, object] = field(default_factory=dict)
    receivables: pd.Series | None = None
    stale_mark_exposure: dict[str, Any] = field(default_factory=dict)
    missing_execution_prices: tuple[dict[str, Any], ...] = ()


def valuation_summary(marks: list[dict[str, Any]], limit: float, nav: pd.Series) -> dict[str, Any]:
    """Apply the limit to each session, including gaps that later closed."""
    if isinstance(limit, (bool, np.bool_)) or not np.isfinite(limit) or limit < 0:
        raise ValueError("max_stale_exposure must be finite and non-negative")
    dates = pd.to_datetime(nav.index, utc=True)
    rows = [
        r
        for r in marks
        if len(dates) and dates[0] <= pd.to_datetime(r["date"], utc=True) <= dates[-1]
    ]
    totals: dict[str, float] = {}
    unknown = False
    for row in rows:
        if row["reason"] == "scheduled closure" or row["exposure"] is None:
            continue
        unknown |= row["reason"] == "unknown calendar"
        totals[row["date"]] = totals.get(row["date"], 0.0) + row["exposure"]
    peak = max(totals.values(), default=0.0)
    insolvent = nav.le(0).any()
    reason = (
        "insolvency"
        if insolvent
        else "unknown calendar"
        if unknown
        else "stale exposure exceeds max_stale_exposure"
        if peak > limit
        else None
    )
    return dict(
        status="insolvent"
        if insolvent
        else "unknown"
        if unknown
        else "stale"
        if totals
        else "observed",
        blocked=bool(reason),
        reason=reason,
        peak=peak if totals or not insolvent else None,
        max_stale_exposure=float(limit),
        marks=rows,
        sessions=totals,
    )


def _with_valuation(
    result: LedgerResult,
    prices: pd.DataFrame,
    resolver: ContractSpecResolver,
    expected_sessions: Mapping[str, pd.DatetimeIndex] | None,
    max_stale_exposure: float,
) -> LedgerResult:
    prices = prices.reindex_like(result.positions)
    marks: list[dict[str, Any]] = []
    dates = pd.DatetimeIndex(result.nav.index)
    for symbol in prices.columns.tolist():
        spec = resolver(symbol)
        sessions = (expected_sessions or {}).get(symbol)
        timeline = dates
        calendar = None
        if sessions is not None and len(dates):
            calendar = set(pd.DatetimeIndex(sessions).date)
            # Audit missing whole sessions without inventing account observations.
            absent = sorted(
                d for d in calendar.difference(dates.date) if dates[0].date() < d < dates[-1].date()
            )
            if absent:
                timeline = dates.union(pd.DatetimeIndex(absent, tz=dates.tz))
        px = prices[symbol].reindex(timeline).to_numpy(dtype=float)
        valid = np.isfinite(px)
        if spec.asset_class != AssetClass.FUTURE or spec.inverse:
            valid &= px > 0
        if valid.all():
            continue
        source = dates.get_indexer(timeline, method="ffill")
        held = result.positions[symbol].ne(0).to_numpy()[source]
        last = np.maximum.accumulate(np.where(valid, np.arange(len(valid)), -1))
        for pos in np.flatnonzero(~valid & held):
            i = int(pos)
            day = timeline[i]
            prior = int(last[i])
            known = (
                calendar is not None
                and sessions is not None
                and sessions[0].date() <= day.date() <= sessions[-1].date()
            )
            closed = known and calendar is not None and day.date() not in calendar
            value = abs(float(result.exposure_values[symbol].iloc[source[i]]))
            capital = float(result.nav.iloc[source[i]])
            marks.append(
                dict(
                    date=day.isoformat(),
                    instrument=symbol,
                    age=i - prior if prior >= 0 else None,
                    last_mark=timeline[prior].isoformat() if prior >= 0 else None,
                    exposure=value / capital if capital > 0 else None,
                    reason="scheduled closure"
                    if closed
                    else "missing close"
                    if known
                    else "unknown calendar",
                )
            )
    marks.sort(key=lambda r: (r["date"], r["instrument"]))
    return replace(
        result, stale_mark_exposure=valuation_summary(marks, max_stale_exposure, result.nav)
    )


class PortfolioLedger:
    """Single owner of cash, positions, marks and average entry prices."""

    def __init__(
        self,
        *,
        initial_cash: float,
        instruments: Sequence[str],
        contract_spec_resolver: ContractSpecResolver,
        settlement_currency: str = "USD",
        cash_yield_annual: Decimal = Decimal(0),
    ) -> None:
        self.cash: float
        self.initial_cash = float(initial_cash)
        self.instruments = list(instruments)
        self.cash_yield_annual = cash_yield_annual
        self.settlement_currency = settlement_currency
        self._contract_specs: dict[str, ContractSpec] = {}

        def _validated_contract_spec(instrument: str) -> ContractSpec:
            key = str(instrument)
            spec = self._contract_specs.get(key)
            if spec is None:
                spec = contract_spec_resolver(instrument)
                spec.validate_settlement_currency(self.settlement_currency)
                self._contract_specs[key] = spec
            return spec

        self._contract_spec = _validated_contract_spec
        # Validate the complete universe before any fill mutates cash.
        for instrument in self.instruments:
            spec = self._contract_spec(instrument)
            if cash_yield_annual and spec.asset_class.value != "equity":
                raise ValueError("cash yield supports equities only")
        self.reset()

    def accrue_cash_interest(self, period_return: float) -> None:
        if self.cash < -1e-8 or any(q < -1e-12 for q in self.positions.values()):
            raise ValueError("cash yield requires a fully funded long-only equity book")
        self.cash = float(Decimal(str(self.cash)) * (1 + Decimal(str(period_return))))

    def reset(self) -> None:
        """Reset all per-run state while preserving configuration."""
        self.cash = self.initial_cash
        self._settlements: dict[str, Decimal] = {}
        self.positions: dict[str, float] = {instrument: 0.0 for instrument in self.instruments}
        self.average_entry_price: dict[str, float | None] = {
            instrument: None for instrument in self.instruments
        }
        self.last_valid_price: dict[str, float | None] = {
            instrument: None for instrument in self.instruments
        }
        self._dates = []
        self._nav_rows = []
        self._cash_rows = []
        self.receivable = 0.0
        self._receivables: list[float] = []
        self._position_rows = []
        self._position_value_rows = []
        self._exposure_value_rows = []
        self._average_entry_rows = []
        self._margin_rows = []
        self._history_index: pd.Index | None = None
        self._history_cursor = 0
        self._history_nav: np.ndarray | None = None
        self._history_cash: np.ndarray | None = None
        self._history_positions: np.ndarray | None = None
        self._history_position_values: np.ndarray | None = None
        self._history_exposure_values: np.ndarray | None = None
        self._history_average_entry: np.ndarray | None = None
        self._history_margin: np.ndarray | None = None
        self._last_nav = self.initial_cash

    def prepare_history(self, dates: Sequence[object] | pd.Index) -> None:
        """Preallocate a fixed-size recording buffer for a simulator run."""
        # Reconstruct from scalar labels so ``result()`` retains the legacy
        # index metadata (notably DatetimeIndex.freq=None from appended rows).
        index = pd.Index(list(dates))
        rows = len(index)
        columns = len(self.instruments)
        self._history_index = index
        self._history_cursor = 0
        self._history_nav = np.empty(rows, dtype=float)
        self._history_cash = np.empty(rows, dtype=float)
        self._history_positions = np.empty((rows, columns), dtype=float)
        self._history_position_values = np.empty((rows, columns), dtype=float)
        self._history_exposure_values = np.empty((rows, columns), dtype=float)
        self._history_average_entry = np.empty((rows, columns), dtype=float)
        self._history_margin = np.empty((rows, columns), dtype=float)

    def contract_spec(self, instrument: str) -> ContractSpec:
        """Resolve the immutable contract specification for an instrument."""
        return self._contract_spec(instrument)

    def is_valid_price(self, value: object, instrument: str | None = None) -> bool:
        """Return whether a mark can be used for the instrument.

        Finite zero and negative prices are legal for non-inverse futures.
        Other assets, including inverse contracts, require a positive price.
        """
        try:
            numeric = float(value)
            if not np.isfinite(numeric):
                return False
            if instrument is None:
                return numeric > 0.0
            spec = self._contract_spec(instrument)
            if spec.asset_class == AssetClass.FUTURE and not spec.inverse:
                return True
            return numeric > 0.0
        except (TypeError, ValueError, OverflowError):
            return False

    def observe_mark(self, instrument: str, price: object) -> None:
        """Remember the latest usable market price, including futures zero."""
        if self.is_valid_price(price, instrument):
            self.last_valid_price[instrument] = float(price)

    def price_for_valuation(self, instrument: str, price: object) -> float | None:
        """Resolve current, last-valid, then entry price for valuation."""
        if self.is_valid_price(price, instrument):
            return float(price)
        last = self.last_valid_price.get(instrument)
        if last is not None and self.is_valid_price(last, instrument):
            return float(last)
        entry = self.average_entry_price.get(instrument)
        if entry is not None and self.is_valid_price(entry, instrument):
            return float(entry)
        return None

    def trade_notional(self, instrument: str, quantity: float, price: float) -> float:
        """Absolute exposure notional for commissions and audit."""
        return self._contract_spec(instrument).notional(quantity, price)

    def trade_cash_value(self, instrument: str, quantity: float, price: float) -> float:
        """Unsigned-quantity transaction value with the market price sign."""
        spec = self._contract_spec(instrument)
        if spec.asset_class == AssetClass.FUTURE:
            return 0.0
        if spec.inverse:
            return spec.notional(quantity, price)
        return abs(float(quantity)) * float(price) * float(spec.multiplier) * float(spec.lot_size)

    def _variation(self, instrument: str, quantity: float, price: float) -> Decimal:
        """Profit since the last fill or daily settlement. Marking alone cannot move cash."""
        if not quantity:
            return Decimal(0)
        spec = self._contract_spec(instrument)
        base = self._settlements[instrument]
        mark = Decimal(str(price))
        scale = Decimal(str(quantity)) * Decimal(str(spec.multiplier))
        if spec.inverse:
            return scale * (1 / base - 1 / mark)
        return scale * Decimal(str(spec.lot_size)) * (mark - base)

    def signed_position_value(self, instrument: str, quantity: float, price: float) -> float:
        """Mark a signed position using its instrument contract convention."""
        spec = self._contract_spec(instrument)
        if spec.asset_class == AssetClass.FUTURE:
            return float(self._variation(instrument, quantity, price))
        if spec.inverse:
            return float(-np.sign(quantity) * spec.notional(quantity, price))
        return float(quantity) * float(price) * float(spec.multiplier) * float(spec.lot_size)

    def apply_fill(self, fill: Fill) -> FillAccounting:
        """Apply one fill atomically to positions, average entry and cash."""
        previous_position = float(self.positions.get(fill.instrument, 0.0))
        signed_quantity = (
            float(fill.quantity) if fill.side == OrderSide.BUY else -float(fill.quantity)
        )
        new_position = previous_position + signed_quantity
        if (
            not self.is_valid_price(fill.fill_price, fill.instrument)
            or not np.isfinite(fill.quantity)
            or fill.quantity <= 0
            or not np.isfinite(fill.commission)
            or fill.commission < 0
        ):
            raise ValueError("Invalid fill price, quantity or commission")
        average = self.updated_average_entry_price(
            previous_position=previous_position,
            previous_avg_price=self.average_entry_price.get(fill.instrument),
            signed_fill_qty=signed_quantity,
            fill_price=float(fill.fill_price),
        )

        notional = self.trade_notional(
            fill.instrument, float(fill.quantity), float(fill.fill_price)
        )
        cash_value = self.trade_cash_value(
            fill.instrument, float(fill.quantity), float(fill.fill_price)
        )
        spec = self._contract_spec(fill.instrument)
        signed_cost = -notional if spec.inverse else cash_value
        cash = (
            self.cash
            + (-signed_cost if fill.side == OrderSide.BUY else signed_cost)
            - fill.commission
        )
        if spec.asset_class == AssetClass.FUTURE:
            variation = self._variation(fill.instrument, previous_position, fill.fill_price)
            cash = float(Decimal(str(self.cash)) + variation - Decimal(str(fill.commission)))
        if not all(np.isfinite(v) for v in (cash, new_position, notional, cash_value)):
            raise ValueError("Nonfinite ledger projection")
        if spec.asset_class == AssetClass.FUTURE:
            self._settlements[fill.instrument] = Decimal(str(fill.fill_price))
        self.positions[fill.instrument] = new_position
        self.average_entry_price[fill.instrument] = average
        self.cash = cash

        return FillAccounting(
            trade_notional=float(notional),
            transaction_cash_value=float(cash_value),
            signed_quantity=signed_quantity,
            previous_position=previous_position,
            new_position=new_position,
        )

    def mark_to_market(self, prices: Mapping[str, object]) -> tuple[float, dict[str, float]]:
        """Return NAV and per-instrument values at current/frozen marks."""
        position_values: dict[str, float] = {}
        total_position_value = 0.0
        for instrument in self.instruments:
            quantity = float(self.positions.get(instrument, 0.0))
            if abs(quantity) <= 1e-12:
                position_values[instrument] = 0.0
                continue
            price = self.price_for_valuation(instrument, prices.get(instrument))
            if price is None:
                position_values[instrument] = 0.0
                continue
            value = self.signed_position_value(instrument, quantity, price)
            position_values[instrument] = value
            total_position_value += value
        nav = float(self.cash + total_position_value + self.receivable)
        self._last_nav = nav
        return nav, position_values

    def margin_by_instrument(self, prices: Mapping[str, object] | None = None) -> dict[str, float]:
        """Compute current collateral requirement per instrument."""
        prices = prices or {}
        result: dict[str, float] = {}
        for instrument in self.instruments:
            quantity = float(self.positions.get(instrument, 0.0))
            if abs(quantity) <= 1e-12:
                result[instrument] = 0.0
                continue
            price = self.price_for_valuation(instrument, prices.get(instrument))
            if price is None:
                result[instrument] = 0.0
                continue
            result[instrument] = float(
                self._contract_spec(instrument).margin_required(quantity, price)
            )
        return result

    def exposure_values(self, prices: Mapping[str, object] | None = None) -> dict[str, float]:
        """Return signed economic exposure, independent of accounting marks."""
        prices = prices or {}
        result: dict[str, float] = {}
        for instrument in self.instruments:
            quantity = float(self.positions.get(instrument, 0.0))
            if abs(quantity) <= 1e-12:
                result[instrument] = 0.0
                continue
            price = self.price_for_valuation(instrument, prices.get(instrument))
            if price is None:
                result[instrument] = 0.0
                continue
            result[instrument] = float(np.sign(quantity)) * self._contract_spec(
                instrument
            ).notional(quantity, price)
        return result

    def exposure_weights(
        self,
        *,
        prices: Mapping[str, object] | None = None,
        nav: float | None = None,
    ) -> dict[str, float]:
        """Return signed notional exposure divided by current NAV."""
        current_nav = self._last_nav if nav is None else float(nav)
        if abs(current_nav) <= 1e-12:
            return {instrument: 0.0 for instrument in self.instruments}
        return {
            instrument: value / current_nav
            for instrument, value in self.exposure_values(prices).items()
        }

    def snapshot(
        self,
        *,
        prices: Mapping[str, object] | None = None,
        nav: float | None = None,
    ) -> PortfolioSnapshot:
        """Publish an immutable view for pre-trade checks."""
        resolved_prices = {
            instrument: self.price_for_valuation(instrument, (prices or {}).get(instrument))
            for instrument in self.instruments
        }
        margin = self.margin_by_instrument(prices)
        current_nav = self._last_nav if nav is None else float(nav)
        margin_used = float(sum(margin.values()))
        return PortfolioSnapshot(
            cash=float(self.cash),
            nav=current_nav,
            positions=dict(self.positions),
            prices=resolved_prices,
            margin_used=margin_used,
            buying_power=current_nav - margin_used - max(0.0, self.receivable),
        )

    def record(
        self,
        *,
        date: object,
        nav: float,
        position_values: Mapping[str, float],
        prices: Mapping[str, object],
    ) -> None:
        """Append one end-of-bar accounting snapshot."""
        if self._settlements:
            settled = dict(position_values)
            balance = Decimal(str(self.cash))
            for symbol in self._settlements:
                mark = self.price_for_valuation(symbol, prices.get(symbol))
                if mark is not None and self.positions[symbol]:
                    balance += self._variation(symbol, self.positions[symbol], mark)
                    self._settlements[symbol] = Decimal(str(mark))
                    settled[symbol] = 0.0
            self.cash = float(balance)
            position_values = settled
        self._receivables.append(self.receivable)
        margin = self.margin_by_instrument(prices)
        exposure_values = self.exposure_values(prices)
        if self._history_index is not None:
            row = self._history_cursor
            if row >= len(self._history_index):
                raise RuntimeError("portfolio history buffer is full")
            if date != self._history_index[row]:
                raise ValueError(
                    "portfolio history date does not match the prepared simulation index"
                )
            assert self._history_nav is not None
            assert self._history_cash is not None
            assert self._history_positions is not None
            assert self._history_position_values is not None
            assert self._history_exposure_values is not None
            assert self._history_average_entry is not None
            assert self._history_margin is not None
            self._history_nav[row] = float(nav)
            self._history_cash[row] = float(self.cash)
            for column, instrument in enumerate(self.instruments):
                self._history_positions[row, column] = float(self.positions.get(instrument, 0.0))
                self._history_position_values[row, column] = float(
                    position_values.get(instrument, 0.0)
                )
                self._history_exposure_values[row, column] = float(
                    exposure_values.get(instrument, 0.0)
                )
                average_entry = self.average_entry_price.get(instrument)
                self._history_average_entry[row, column] = (
                    np.nan if average_entry is None else float(average_entry)
                )
                self._history_margin[row, column] = float(margin.get(instrument, 0.0))
            self._history_cursor += 1
            return
        self._dates.append(date)
        self._nav_rows.append(float(nav))
        self._cash_rows.append(float(self.cash))
        self._position_rows.append(dict(self.positions))
        self._position_value_rows.append(dict(position_values))
        self._exposure_value_rows.append(exposure_values)
        self._average_entry_rows.append(dict(self.average_entry_price))
        self._margin_rows.append(margin)

    def result(self) -> LedgerResult:
        """Build immutable pandas outputs and validate their identity."""
        if self._history_index is not None:
            rows = slice(0, self._history_cursor)
            index = self._history_index[rows]
            assert self._history_nav is not None
            assert self._history_cash is not None
            assert self._history_positions is not None
            assert self._history_position_values is not None
            assert self._history_exposure_values is not None
            assert self._history_average_entry is not None
            assert self._history_margin is not None
            nav = pd.Series(self._history_nav[rows].copy(), index=index, name="nav")
            cash = pd.Series(self._history_cash[rows].copy(), index=index, name="cash")
            positions = pd.DataFrame(
                self._history_positions[rows].copy(), index=index, columns=self.instruments
            )
            position_values = pd.DataFrame(
                self._history_position_values[rows].copy(),
                index=index,
                columns=self.instruments,
            )
            exposure_values = pd.DataFrame(
                self._history_exposure_values[rows].copy(),
                index=index,
                columns=self.instruments,
            )
            average_entry = pd.DataFrame(
                self._history_average_entry[rows].copy(),
                index=index,
                columns=self.instruments,
            )
            margin_by_instrument = pd.DataFrame(
                self._history_margin[rows].copy(), index=index, columns=self.instruments
            )
        else:
            index = pd.Index(self._dates)
            nav = pd.Series(self._nav_rows, index=index, dtype=float, name="nav")
            cash = pd.Series(self._cash_rows, index=index, dtype=float, name="cash")
            positions = pd.DataFrame(
                self._position_rows, index=index, columns=self.instruments, dtype=float
            ).fillna(0.0)
            position_values = pd.DataFrame(
                self._position_value_rows,
                index=index,
                columns=self.instruments,
                dtype=float,
            ).fillna(0.0)
            exposure_values = pd.DataFrame(
                self._exposure_value_rows,
                index=index,
                columns=self.instruments,
                dtype=float,
            ).fillna(0.0)
            average_entry = pd.DataFrame(
                self._average_entry_rows,
                index=index,
                columns=self.instruments,
                dtype=float,
            )
            margin_by_instrument = pd.DataFrame(
                self._margin_rows, index=index, columns=self.instruments, dtype=float
            ).fillna(0.0)
        margin_used = margin_by_instrument.sum(axis=1).rename("margin_used")
        receivables = pd.Series(self._receivables, index=index, dtype=float, name="receivables")
        buying_power = (nav - margin_used - receivables.clip(lower=0)).rename("buying_power")
        book_weights = weights_from_position_values(position_values, nav)
        exposure_weights = weights_from_position_values(exposure_values, nav)
        returns = nav.pct_change().fillna(0.0).rename("returns")

        _assert_accounting_identity(nav, cash + receivables, position_values)
        return LedgerResult(
            receivables=receivables,
            nav=nav,
            cash=cash,
            positions=positions,
            position_values=position_values,
            weights=exposure_weights,
            book_weights=book_weights,
            exposure_values=exposure_values,
            exposure_weights=exposure_weights,
            returns=returns,
            margin_by_instrument=margin_by_instrument,
            margin_used=margin_used,
            buying_power=buying_power,
            average_entry_price=dict(self.average_entry_price),
            average_entry_price_history=average_entry,
        )

    @staticmethod
    def updated_average_entry_price(
        *,
        previous_position: float,
        previous_avg_price: float | None,
        signed_fill_qty: float,
        fill_price: float,
    ) -> float | None:
        """Update average entry after scale-in, reduction, close or reversal."""
        new_position = previous_position + signed_fill_qty
        if abs(new_position) <= 1e-12:
            return None
        if abs(previous_position) <= 1e-12:
            return fill_price

        same_direction = (previous_position > 0 and signed_fill_qty > 0) or (
            previous_position < 0 and signed_fill_qty < 0
        )
        if same_direction:
            previous_abs = abs(previous_position)
            fill_abs = abs(signed_fill_qty)
            previous_avg = fill_price if previous_avg_price is None else previous_avg_price
            return (previous_avg * previous_abs + fill_price * fill_abs) / (previous_abs + fill_abs)

        if (previous_position > 0 and new_position > 0) or (
            previous_position < 0 and new_position < 0
        ):
            return previous_avg_price
        return fill_price


def weights_from_position_values(position_values: pd.DataFrame, nav: pd.Series) -> pd.DataFrame:
    """Return finite realized weights, including when NAV is zero."""
    return position_values.divide(nav, axis=0).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _margin_history(
    *,
    positions: pd.DataFrame,
    prices: pd.DataFrame,
    contract_spec_resolver: ContractSpecResolver,
) -> pd.DataFrame:
    marked_prices = prices.reindex(index=positions.index, columns=positions.columns).ffill()
    margin = pd.DataFrame(0.0, index=positions.index, columns=positions.columns, dtype=float)
    for instrument in positions.columns:
        spec = contract_spec_resolver(instrument)
        quantity = positions[instrument].to_numpy(dtype=float)
        price = marked_prices[instrument].to_numpy(dtype=float)
        active = (np.abs(quantity) > 1e-12) & np.isfinite(price)
        if spec.margin > 0:
            required = np.abs(quantity) * spec.margin
        elif spec.inverse:
            with np.errstate(divide="ignore", invalid="ignore"):
                required = np.where(price != 0, np.abs(quantity) * spec.multiplier / price, 0.0)
        else:
            required = np.abs(quantity) * np.abs(price) * spec.multiplier * spec.lot_size
        margin[instrument] = np.where(active, np.nan_to_num(required, nan=0.0), 0.0)
    return margin


def build_weight_ledger(
    *,
    actual_weights: pd.DataFrame,
    portfolio_returns: pd.Series,
    prices: pd.DataFrame,
    initial_capital: float,
    rebalance_flags: pd.Series,
    cost_model: WeightCostModel,
    contract_spec_resolver: ContractSpecResolver,
    settlement_currency: str = "USD",
    expected_sessions: Mapping[str, pd.DatetimeIndex] | None = None,
    max_stale_exposure: float = 0.0,
) -> tuple[LedgerResult, WeightCostBreakdown, pd.DataFrame]:
    """Build the recursive compatibility ledger for target-weight mode.

    The path remains close-to-close and uses implied rather than broker fills,
    but positions, audited trades, costs and post-cost NAV are solved from one
    self-financing capital trajectory.
    """
    marked_prices = prices.reindex(
        index=actual_weights.index, columns=actual_weights.columns
    ).ffill()
    trade_unit_values = pd.DataFrame(
        np.nan,
        index=actual_weights.index,
        columns=actual_weights.columns,
        dtype=float,
    )
    specs: dict[str, ContractSpec] = {}
    for instrument in actual_weights.columns:
        spec = contract_spec_resolver(instrument)
        spec.validate_settlement_currency(settlement_currency)
        specs[instrument] = spec
        raw_price = prices.reindex(index=actual_weights.index)[instrument].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            if spec.inverse:
                unit_value = spec.multiplier / raw_price
            else:
                unit_value = raw_price.abs() * spec.multiplier * spec.lot_size
        trade_unit_values[instrument] = unit_value.where(raw_price.notna())

    nav, net_returns, cost_breakdown = solve_recursive_weight_costs(
        actual_weights=actual_weights,
        prices=prices,
        gross_returns=portfolio_returns,
        initial_capital=initial_capital,
        rebalance_flags=rebalance_flags,
        cost_model=cost_model,
        trade_unit_values=trade_unit_values,
    )

    actual_weights = actual_weights.loc[nav.index]
    marked_prices = marked_prices.loc[nav.index]
    terminal = bool(len(nav) and nav.iloc[-1] <= 0)
    if terminal:
        rebalance_flags = rebalance_flags.reindex(nav.index).copy()
        rebalance_flags.iloc[-1] = False
    desired_exposure = actual_weights.multiply(nav, axis=0)
    positions = pd.DataFrame(
        0.0,
        index=actual_weights.index,
        columns=actual_weights.columns,
        dtype=float,
    )
    position_values = positions.copy()
    exposure_values = positions.copy()
    for instrument in actual_weights.columns:
        spec = specs[instrument]
        price = marked_prices[instrument].to_numpy(dtype=float)
        target_value = desired_exposure[instrument].to_numpy(dtype=float)
        # Same per-cell semantics as spec.notional()/the previous scalar loop,
        # expressed column-wise: cells with an unusable price or non-positive
        # unit notional keep quantity/value 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            if spec.inverse:
                unit_notional = np.where(price != 0, spec.multiplier / price, 0.0)
            else:
                unit_notional = np.abs(price) * spec.multiplier * spec.lot_size
            usable = np.isfinite(price) & np.isfinite(unit_notional) & (unit_notional > 0.0)
            quantity = np.where(usable, target_value / unit_notional, 0.0)
            if terminal:
                quantity[-1] = quantity[-2] if len(quantity) > 1 else 0.0
            if spec.inverse:
                # sign(q) * notional(q, p) == q * multiplier / p
                exposure = np.where(usable, quantity * spec.multiplier / price, 0.0)
                value = -exposure
            else:
                exposure = np.where(
                    usable,
                    quantity * np.abs(price) * spec.multiplier * spec.lot_size,
                    0.0,
                )
                value = np.where(
                    usable,
                    quantity * price * spec.multiplier * spec.lot_size,
                    0.0,
                )
        positions[instrument] = quantity
        exposure_values[instrument] = exposure
        position_values[instrument] = 0.0 if spec.asset_class == AssetClass.FUTURE else value
    cash = (nav - position_values.sum(axis=1)).rename("cash")
    realized_weights = weights_from_position_values(exposure_values, nav)
    book_weights = weights_from_position_values(position_values, nav)
    margin_by_instrument = _margin_history(
        positions=positions,
        prices=marked_prices,
        contract_spec_resolver=contract_spec_resolver,
    )
    margin_used = margin_by_instrument.sum(axis=1).rename("margin_used")
    buying_power = (nav - margin_used).rename("buying_power")
    returns = net_returns.rename("returns")
    position_changes = positions.diff().fillna(positions)
    position_changes.loc[~rebalance_flags.reindex(positions.index).fillna(False), :] = 0.0

    if isinstance(cost_model, FixedBpsWeightCostModel) and not np.allclose(
        position_changes.to_numpy(dtype=float),
        cost_breakdown.quantity_deltas.to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-8,
    ):
        raise AssertionError(
            "weight-mode position changes do not reconcile with costed quantity deltas"
        )

    _assert_accounting_identity(nav, cash, position_values)
    return (
        _with_valuation(
            LedgerResult(
                nav=nav,
                cash=cash,
                positions=positions,
                position_values=position_values,
                weights=realized_weights,
                book_weights=book_weights,
                exposure_values=exposure_values,
                exposure_weights=realized_weights,
                returns=returns,
                margin_by_instrument=margin_by_instrument,
                margin_used=margin_used,
                buying_power=buying_power,
            ),
            prices,
            contract_spec_resolver,
            expected_sessions,
            max_stale_exposure,
        ),
        cost_breakdown,
        position_changes,
    )


def _assert_accounting_identity(
    nav: pd.Series,
    cash: pd.Series,
    position_values: pd.DataFrame,
    *,
    rtol: float = 1e-10,
    atol: float = 1e-8,
) -> None:
    """Fail fast when common ledger outputs do not reconcile."""
    rhs = cash.reindex(nav.index) + position_values.sum(axis=1).reindex(nav.index)
    if nav.isna().any() or rhs.isna().any():
        raise ValueError("Accounting identity inputs contain missing values")
    if not np.allclose(nav.to_numpy(), rhs.to_numpy(), rtol=rtol, atol=atol):
        max_abs = float(np.max(np.abs(nav.to_numpy() - rhs.to_numpy())))
        raise AssertionError(f"NAV accounting identity failed; max_abs_diff={max_abs:.12g}")
