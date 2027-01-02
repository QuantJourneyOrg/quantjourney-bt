"""
PortfolioData - Institutional Portfolio State Container
=======================================================

PortfolioData stores auditable portfolio state: NAV, realized cash, positions,
target weights, realized weights, returns, costs, drawdowns, and derived
analytics. It is designed for deterministic backtest replay, portfolio
accounting, and institutional-grade report generation.

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from backtester.portfolio.config import resolve_risk_free_rate
from backtester.portfolio.instr_data import InstrumentData
from backtester.portfolio.schemas import (
    validate_nav_series,
    validate_weights_frame,
)
from backtester.utils.decorators import error_logger


# PortfolioData class ------------------------------------------------------------------
@dataclass
class PortfolioData:
    """
    Class to store portfolio data and compute various portfolio metrics

    Timezone convention (important):
        ``__post_init__`` silently converts ALL datetime indices (NAV,
        weights, positions, cash, flags, calendar) to tz-aware UTC —
        tz-naive input indices are localized to UTC, tz-aware ones are
        converted. This happens even if the series you passed in was
        tz-naive. Consequence: joining/aligning any PortfolioData series
        (e.g. ``portfolio_data.net_asset_value``) with an external
        tz-naive series raises
        ``TypeError: Cannot join tz-naive with tz-aware DatetimeIndex``.
        Remedy: strip the timezone first, e.g.
        ``nav = pd.Series(pd_data.net_asset_value); nav.index = nav.index.tz_localize(None)``
        (or localize your external series to UTC instead).

    Attributes:
        instruments (InstrumentData): InstrumentData object, containing instrument data
        net_asset_value (pd.Series): Net Asset Value, per date.
            NOTE: after construction its index is ALWAYS tz-aware UTC
            (converted in ``__post_init__``), regardless of the timezone
            of the series passed in. Use ``.index.tz_localize(None)`` on a
            copy before joining with tz-naive data.
        input_weights: Initial weights, for example
            ``{'AAPL': 0.5, 'MSFT': 0.5}``.
        rebalance_flags (Optional[pd.Series]): Rebalance flags, e.g True if rebalancing is needed
        asset_name_map (Optional[Dict[str, str]]): Asset name mapping e.g. {'AAPL': 'Apple Inc.'}
        trading_calendar (Optional[pd.Series]): Trading calendar
        weights (Optional[pd.DataFrame]): Weights, per date
        positions (Optional[pd.DataFrame]): Portfolio positions, per date
        cash_buffer (Optional[pd.Series]): Cash buffer, per date
        returns (Optional[pd.Series]): Daily returns
        cumulative_returns (Optional[pd.Series]): Cumulative returns
        volatility (Optional[pd.Series]): Daily volatility
        total_pnl (Optional[pd.Series]): Total PnL
        total_transaction_costs (Optional[pd.Series]): Total transaction costs
        sharpe_ratio (Optional[pd.Series]): Sharpe ratio
        drawdown (Optional[pd.Series]): Drawdown
    """

    instruments: InstrumentData
    net_asset_value: pd.Series

    input_weights: np.ndarray | pd.DataFrame | dict[str, float] | None = None
    rebalance_flags: pd.Series | None = None
    rebalance_decision_flags: pd.Series | None = None
    rebalance_submission_flags: pd.Series | None = None
    rebalance_fill_flags: pd.Series | None = None
    asset_name_map: dict[str, str] | None = None
    trading_calendar: pd.Series | None = None
    periods_per_year: int = 252

    weights: pd.DataFrame | None = None
    positions: pd.DataFrame | None = None
    position_values: pd.DataFrame | None = None
    exposure_values: pd.DataFrame | None = None
    exposure_weights: pd.DataFrame | None = None
    cash_buffer: float | pd.Series = 0.05  # Default to 5% cash buffer
    # Optional actual cash time series (distinct from configuration buffer)
    cash: pd.Series | None = None
    margin_by_instrument: pd.DataFrame | None = None
    margin_used: pd.Series | None = None
    buying_power: pd.Series | None = None

    # It is useful to store the following metrics for quick access in the backtesting engine:
    returns: pd.Series | None = None
    returns_for_metrics: pd.Series | None = None
    cumulative_returns: pd.Series | None = None
    volatility: pd.Series | None = None
    total_pnl: pd.Series | None = None
    total_transaction_costs: pd.Series | None = None
    implied_trade_values: pd.DataFrame | None = None
    pre_trade_nav: pd.Series | None = None
    sharpe_ratio: pd.Series | None = None
    drawdown: pd.Series | None = None
    _version: int = field(default=0, repr=False)
    _skip_initial_metrics: bool = field(default=False, repr=False)
    receivables: pd.Series | None = None
    funding_profile: dict[str, object] = field(default_factory=dict)
    stale_mark_exposure: dict[str, Any] = field(default_factory=dict)
    missing_execution_prices: tuple[dict[str, object], ...] = ()
    risk_free_rate: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """
        Post-initialization method to validate the data
        """
        self._convert_timezone("UTC")
        self._validate_index_integrity()
        self._validate_data()
        if not self._skip_initial_metrics:
            self._calculate_aggregate_metrics()

    @error_logger("Error validating data")
    def _validate_data(self):
        """
        Validate the data DataFrame to ensure it has the required columns
        """
        # Required attributes validation
        if self.instruments is None:
            raise ValueError("PortfolioData is missing the required attribute: instruments")

        if not isinstance(self.instruments, InstrumentData):
            raise ValueError("instruments must be an InstrumentData object")

        if self.net_asset_value is None:
            raise ValueError("PortfolioData is missing the required attribute: net_asset_value")

        if not isinstance(self.net_asset_value, pd.Series):
            raise ValueError("net_asset_value must be a pandas Series")
        # Schema validation for core frames
        validate_nav_series(self.net_asset_value)
        if self.weights is not None:
            validate_weights_frame(self.weights, self.instrument_names)

    @error_logger("Error converting timezone")
    def _convert_timezone(self, timezone: str = "UTC") -> None:
        """
        Convert all datetime indices to the specified timezone.
        """

        def ensure_datetime_and_convert(index: pd.Index) -> pd.DatetimeIndex:
            dates = pd.DatetimeIndex(index)
            return dates.tz_convert(timezone) if dates.tz else dates.tz_localize(timezone)

        # Convert the timezone for each attribute safely
        if self.net_asset_value is not None:
            self.net_asset_value.index = ensure_datetime_and_convert(self.net_asset_value.index)
        if self.weights is not None:
            self.weights.index = ensure_datetime_and_convert(self.weights.index)
        if self.positions is not None:
            self.positions.index = ensure_datetime_and_convert(self.positions.index)
        if self.position_values is not None:
            self.position_values.index = ensure_datetime_and_convert(self.position_values.index)
        if self.exposure_values is not None:
            self.exposure_values.index = ensure_datetime_and_convert(self.exposure_values.index)
        if self.exposure_weights is not None:
            self.exposure_weights.index = ensure_datetime_and_convert(self.exposure_weights.index)
        if self.cash is not None:
            self.cash.index = ensure_datetime_and_convert(self.cash.index)
        if self.receivables is not None:
            self.receivables.index = ensure_datetime_and_convert(self.receivables.index)
        if self.margin_by_instrument is not None:
            self.margin_by_instrument.index = ensure_datetime_and_convert(
                self.margin_by_instrument.index
            )
        if self.margin_used is not None:
            self.margin_used.index = ensure_datetime_and_convert(self.margin_used.index)
        if self.buying_power is not None:
            self.buying_power.index = ensure_datetime_and_convert(self.buying_power.index)
        if self.rebalance_flags is not None:
            self.rebalance_flags.index = ensure_datetime_and_convert(self.rebalance_flags.index)
        if self.rebalance_decision_flags is not None:
            self.rebalance_decision_flags.index = ensure_datetime_and_convert(
                self.rebalance_decision_flags.index
            )
        if self.rebalance_submission_flags is not None:
            self.rebalance_submission_flags.index = ensure_datetime_and_convert(
                self.rebalance_submission_flags.index
            )
        if self.rebalance_fill_flags is not None:
            self.rebalance_fill_flags.index = ensure_datetime_and_convert(
                self.rebalance_fill_flags.index
            )
        if self.trading_calendar is not None:
            self.trading_calendar.index = ensure_datetime_and_convert(self.trading_calendar.index)

    def _validate_index_integrity(self) -> None:
        """Ensure time indices are tz-aware, monotonic, and unique."""

        def normalize(obj: Any, name: str) -> Any:
            if obj is None:
                return None
            if not isinstance(obj.index, pd.DatetimeIndex):
                obj = obj.copy()
                obj.index = pd.to_datetime(obj.index)
            if obj.index.tz is None:
                obj = obj.copy()
                obj.index = obj.index.tz_localize("UTC")
            if obj.index.has_duplicates:
                dup_count = int(obj.index.duplicated().sum())
                raise ValueError(f"{name}: index contains {dup_count} duplicate timestamp(s)")
            if not obj.index.is_monotonic_increasing:
                obj = obj.sort_index()
            return obj

        if self.net_asset_value is not None:
            self.net_asset_value = normalize(self.net_asset_value, "net_asset_value")
        if self.weights is not None:
            self.weights = normalize(self.weights, "weights")
        if self.positions is not None:
            self.positions = normalize(self.positions, "positions")
        if self.position_values is not None:
            self.position_values = normalize(self.position_values, "position_values")
        if self.exposure_values is not None:
            self.exposure_values = normalize(self.exposure_values, "exposure_values")
        if self.exposure_weights is not None:
            self.exposure_weights = normalize(self.exposure_weights, "exposure_weights")
        if self.cash is not None:
            self.cash = normalize(self.cash, "cash")
        if self.receivables is not None:
            self.receivables = normalize(self.receivables, "receivables")
        if self.margin_by_instrument is not None:
            self.margin_by_instrument = normalize(self.margin_by_instrument, "margin_by_instrument")
        if self.margin_used is not None:
            self.margin_used = normalize(self.margin_used, "margin_used")
        if self.buying_power is not None:
            self.buying_power = normalize(self.buying_power, "buying_power")
        if self.rebalance_flags is not None:
            self.rebalance_flags = normalize(self.rebalance_flags, "rebalance_flags")
        if self.rebalance_decision_flags is not None:
            self.rebalance_decision_flags = normalize(
                self.rebalance_decision_flags, "rebalance_decision_flags"
            )
        if self.rebalance_submission_flags is not None:
            self.rebalance_submission_flags = normalize(
                self.rebalance_submission_flags, "rebalance_submission_flags"
            )
        if self.rebalance_fill_flags is not None:
            self.rebalance_fill_flags = normalize(self.rebalance_fill_flags, "rebalance_fill_flags")
        if self.trading_calendar is not None:
            self.trading_calendar = normalize(self.trading_calendar, "trading_calendar")

    @staticmethod
    def _coerce_timestamp_to_index_tz(
        value: str | pd.Timestamp | None,
        index: pd.Index,
    ) -> pd.Timestamp | None:
        """Coerce a user-supplied timestamp to the timezone of a DatetimeIndex."""
        if value is None:
            return None
        ts = pd.Timestamp(value)
        if not isinstance(index, pd.DatetimeIndex):
            return ts
        if index.tz is None:
            return ts.tz_localize(None) if ts.tzinfo is not None else ts
        return ts.tz_convert(index.tz) if ts.tzinfo is not None else ts.tz_localize(index.tz)

    @staticmethod
    def _index_as_utc(index: pd.Index) -> pd.DatetimeIndex:
        idx = pd.DatetimeIndex(index)
        return idx.tz_convert("UTC") if idx.tz is not None else idx.tz_localize("UTC")

    @error_logger("Error calculating aggregate metrics")
    def _calculate_aggregate_metrics(self) -> None:
        """
        Calculate aggregate metrics for the portfolio.
        Uses more stable calculations for returns and drawdowns.
        """
        # Keep display returns separate from metric returns: the first row is a
        # reporting convention, not an observed portfolio return.
        raw_returns = self.net_asset_value.pct_change()
        self.returns_for_metrics = raw_returns.dropna()
        self.returns = raw_returns.fillna(0.0)
        self.cumulative_returns = (1 + self.returns).cumprod() - 1
        periods_per_year = max(int(self.periods_per_year), 1)
        self.volatility = self.returns_for_metrics.rolling(window=20).std() * np.sqrt(
            periods_per_year
        )

        # Improved drawdown calculation using cumulative returns
        wealth_index = 1 + self.cumulative_returns
        previous_peaks = wealth_index.expanding(min_periods=1).max()
        self.drawdown = (wealth_index - previous_peaks) / previous_peaks

        # Initialize optional metrics
        self.total_pnl = self.net_asset_value - self.net_asset_value.iloc[0]

        # Calculate Sharpe ratio if returns and volatility are available
        metric_returns = self.returns_for_metrics
        self.sharpe_ratio = None
        if len(metric_returns) >= 2:
            rate = resolve_risk_free_rate(self.risk_free_rate)
            excess_returns = metric_returns - rate / periods_per_year
            std_dev = excess_returns.std()
            if std_dev > 0 and metric_returns.max() > metric_returns.min():
                self.sharpe_ratio = excess_returns.mean() / std_dev * np.sqrt(periods_per_year)

    # Properties -----------------------------------------------------------------

    @property
    def time_period(self) -> tuple[str, str]:
        """
        Return the start and end dates of the data as strings.
        """
        return (
            str(self.net_asset_value.index[0].date()),
            str(self.net_asset_value.index[-1].date()),
        )

    @property
    def instrument_names(self) -> list[str]:
        """
        Return the list of instrument names in the portfolio.
        """
        # Delegate to InstrumentData accessor
        try:
            return self.instruments.get_instruments()
        except AttributeError:
            # Fallback: attempt to infer from prices columns if needed
            if hasattr(self.instruments, "prices"):
                cols = self.instruments.prices.columns
                return list(dict.fromkeys(cols.get_level_values(0)))
            raise

    @property
    def dates(self) -> pd.DatetimeIndex:
        """
        Return the list of dates in the portfolio data.
        """
        return self.net_asset_value.index

    @property
    def num_instruments(self) -> int:
        """
        Return the number of instruments in the portfolio.
        """
        return len(self.instrument_names)

    @property
    def num_dates(self) -> int:
        """
        Return the number of dates in the portfolio data.
        """
        return len(self.dates)

    @property
    def total_value(self) -> pd.Series:
        """
        Return the total portfolio value over time.
        """
        return self.net_asset_value

    def assert_accounting_identity(
        self,
        *,
        position_values: pd.DataFrame | None = None,
        cash: pd.Series | None = None,
        rtol: float = 1e-10,
        atol: float = 1e-8,
    ) -> None:
        """Validate NAV = cash + receivables + sum(position_values) over aligned dates."""
        pv = position_values if position_values is not None else self.position_values
        cash_series = cash if cash is not None else self.cash
        if pv is None:
            raise ValueError("position_values are required for accounting identity validation")
        if cash_series is None:
            raise ValueError("cash series is required for accounting identity validation")

        lhs, rhs_cash = self.net_asset_value.align(cash_series, join="inner")
        rhs_positions = pv.sum(axis=1).reindex(lhs.index)
        rhs = rhs_cash.reindex(lhs.index) + rhs_positions
        if self.receivables is not None:
            rhs = rhs + self.receivables.reindex(lhs.index)
        if len(lhs) == 0:
            raise ValueError("No overlapping dates for accounting identity validation")
        if rhs.isna().any() or lhs.isna().any():
            raise ValueError("Accounting identity inputs contain missing aligned values")
        if not np.allclose(lhs.to_numpy(), rhs.to_numpy(), rtol=rtol, atol=atol):
            max_abs = float(np.max(np.abs(lhs.to_numpy() - rhs.to_numpy())))
            raise AssertionError(f"NAV accounting identity failed; max_abs_diff={max_abs:.12g}")

    @property
    def average_weights(self) -> pd.Series:
        """
        Return the average weights of each instrument over the entire period.
        """
        if self.weights is None:
            raise ValueError("weights are required to compute average_weights")
        return self.weights.mean()

    # Methods for weights, positions, and value

    def generate_positions(self, strategies: pd.DataFrame):
        """
        Generate positions based on provided strategies and constraints.

        Args:
                strategies: Trading strategies used to generate positions.
        """
        if strategies is None or strategies.empty:
            raise ValueError("Strategies are required to generate positions.")

        warnings.warn(
            "generate_positions(strategies) is a legacy helper. Strategy data "
            "represents signal intent, not executed positions. Prefer the "
            "Backtester execution pipeline: signals -> target_weights -> "
            "orders -> fills -> positions.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.positions = strategies

    def generate_weights(self, *, positions_are_market_values: bool = True):
        """
        Generate weights from position market values and NAV.

        Quantity positions cannot be converted into weights without prices,
        multipliers and FX rates; callers must mark those explicitly elsewhere.
        """
        if self.positions is None:
            raise ValueError("Positions are required to generate weights.")
        if not positions_are_market_values:
            raise ValueError(
                "Cannot generate weights from quantity positions without prices; "
                "provide position market values or use the execution engine."
            )

        pos = self.positions.apply(pd.to_numeric, errors="coerce")
        nav = self.net_asset_value.reindex(pos.index)
        if nav.isna().any():
            raise ValueError("NAV is missing for one or more position dates")
        if (nav == 0).any():
            raise ValueError("Cannot generate weights with zero NAV")
        self.weights = pos.divide(nav, axis=0)
        self._version += 1

    def update_positions(self, new_positions: pd.DataFrame):
        """
        Update the positions DataFrame.
        """
        self.positions = new_positions.copy()
        self._convert_timezone("UTC")
        self._validate_index_integrity()
        self._version += 1

    def update_weights(self, new_weights: pd.DataFrame):
        """
        Update the weights DataFrame.
        """
        self.weights = new_weights.copy()
        self._convert_timezone("UTC")
        self._validate_index_integrity()
        validate_weights_frame(self.weights, self.instrument_names)
        self._version += 1

    def update_cash(self, cash_series: pd.Series) -> None:
        """Update the realized cash time series (not the buffer setting)."""
        self.cash = cash_series.copy()
        self._convert_timezone("UTC")
        self._validate_index_integrity()
        self._version += 1

    def update_accounting_risk(
        self,
        *,
        margin_by_instrument: pd.DataFrame,
        margin_used: pd.Series,
        buying_power: pd.Series,
    ) -> None:
        """Store margin and buying-power histories on the portfolio timeline."""
        self.margin_by_instrument = margin_by_instrument.copy()
        self.margin_used = margin_used.copy()
        self.buying_power = buying_power.copy()
        self._convert_timezone("UTC")
        self._validate_index_integrity()
        self._version += 1

    def update_exposures(
        self,
        *,
        exposure_values: pd.DataFrame,
        exposure_weights: pd.DataFrame,
    ) -> None:
        """Store signed economic exposures separately from accounting values."""
        self.exposure_values = exposure_values.copy()
        self.exposure_weights = exposure_weights.copy()
        self._convert_timezone("UTC")
        self._validate_index_integrity()
        self._version += 1

    def update_net_asset_value(self, new_nav: pd.Series):
        """
        Update the net asset value Series.
        """
        self.net_asset_value = new_nav.copy()
        self._convert_timezone("UTC")
        self._validate_index_integrity()
        self._validate_data()
        self._calculate_aggregate_metrics()
        self._version += 1

    # Immutable-style helpers ---------------------------------------------------
    def with_weights(self, weights: pd.DataFrame) -> "PortfolioData":
        return PortfolioData(
            instruments=self.instruments,
            net_asset_value=self.net_asset_value,
            input_weights=self.input_weights,
            rebalance_flags=self.rebalance_flags,
            rebalance_decision_flags=self.rebalance_decision_flags,
            rebalance_submission_flags=self.rebalance_submission_flags,
            rebalance_fill_flags=self.rebalance_fill_flags,
            asset_name_map=self.asset_name_map,
            trading_calendar=self.trading_calendar,
            periods_per_year=self.periods_per_year,
            risk_free_rate=self.risk_free_rate,
            weights=weights,
            positions=self.positions,
            position_values=self.position_values,
            exposure_values=self.exposure_values,
            exposure_weights=self.exposure_weights,
            cash_buffer=self.cash_buffer,
            funding_profile=self.funding_profile.copy(),
            stale_mark_exposure=self.stale_mark_exposure.copy(),
            missing_execution_prices=self.missing_execution_prices,
            cash=self.cash,
            receivables=self.receivables,
            margin_by_instrument=self.margin_by_instrument,
            margin_used=self.margin_used,
            buying_power=self.buying_power,
            returns=self.returns,
            returns_for_metrics=self.returns_for_metrics,
            cumulative_returns=self.cumulative_returns,
            volatility=self.volatility,
            total_pnl=self.total_pnl,
            total_transaction_costs=self.total_transaction_costs,
            sharpe_ratio=self.sharpe_ratio,
            drawdown=self.drawdown,
            _version=self._version + 1,
        )

    def with_positions(self, positions: pd.DataFrame) -> "PortfolioData":
        return PortfolioData(
            instruments=self.instruments,
            net_asset_value=self.net_asset_value,
            input_weights=self.input_weights,
            rebalance_flags=self.rebalance_flags,
            rebalance_decision_flags=self.rebalance_decision_flags,
            rebalance_submission_flags=self.rebalance_submission_flags,
            rebalance_fill_flags=self.rebalance_fill_flags,
            asset_name_map=self.asset_name_map,
            trading_calendar=self.trading_calendar,
            periods_per_year=self.periods_per_year,
            risk_free_rate=self.risk_free_rate,
            weights=self.weights,
            positions=positions,
            position_values=self.position_values,
            exposure_values=self.exposure_values,
            exposure_weights=self.exposure_weights,
            cash_buffer=self.cash_buffer,
            funding_profile=self.funding_profile.copy(),
            stale_mark_exposure=self.stale_mark_exposure.copy(),
            missing_execution_prices=self.missing_execution_prices,
            cash=self.cash,
            receivables=self.receivables,
            margin_by_instrument=self.margin_by_instrument,
            margin_used=self.margin_used,
            buying_power=self.buying_power,
            returns=self.returns,
            returns_for_metrics=self.returns_for_metrics,
            cumulative_returns=self.cumulative_returns,
            volatility=self.volatility,
            total_pnl=self.total_pnl,
            total_transaction_costs=self.total_transaction_costs,
            sharpe_ratio=self.sharpe_ratio,
            drawdown=self.drawdown,
            _version=self._version + 1,
        )

    def with_net_asset_value(self, nav: pd.Series) -> "PortfolioData":
        pd_obj = PortfolioData(
            instruments=self.instruments,
            net_asset_value=nav,
            input_weights=self.input_weights,
            rebalance_flags=self.rebalance_flags,
            rebalance_decision_flags=self.rebalance_decision_flags,
            rebalance_submission_flags=self.rebalance_submission_flags,
            rebalance_fill_flags=self.rebalance_fill_flags,
            asset_name_map=self.asset_name_map,
            trading_calendar=self.trading_calendar,
            periods_per_year=self.periods_per_year,
            risk_free_rate=self.risk_free_rate,
            weights=self.weights,
            positions=self.positions,
            position_values=self.position_values,
            exposure_values=self.exposure_values,
            exposure_weights=self.exposure_weights,
            cash_buffer=self.cash_buffer,
            funding_profile=self.funding_profile.copy(),
            stale_mark_exposure=self.stale_mark_exposure.copy(),
            missing_execution_prices=self.missing_execution_prices,
            cash=self.cash,
            receivables=self.receivables,
            margin_by_instrument=self.margin_by_instrument,
            margin_used=self.margin_used,
            buying_power=self.buying_power,
            _version=self._version + 1,
        )
        return pd_obj

    @property
    def version(self) -> int:
        return self._version

    # Generic Calculations ------------------------------------------------------------------

    def get_instrument_weights(self, instrument: str) -> pd.Series:
        """
        Return the weights for a specific instrument over time.
        """
        if self.weights is None:
            raise ValueError("weights are required to get instrument weights")
        return self.weights[instrument]

    def get_instrument_value(self, instrument: str) -> pd.Series:
        """
        Return the value of a specific instrument over time.
        """
        if self.weights is None:
            raise ValueError("weights are required to get instrument value")
        return self.net_asset_value * self.weights[instrument]

    def get_portfolio_snapshot(self, date: str | pd.Timestamp) -> pd.Series:
        """
        Return a snapshot of the portfolio weights on a specific date.
        """
        if self.weights is None:
            raise ValueError("weights are required to get a portfolio snapshot")
        return self.weights.loc[date]

    def is_trading_day(self, date: str | pd.Timestamp) -> bool:
        """
        Check if a given date is a trading day.
        """
        if self.trading_calendar is None:
            return True  # Assume all days are trading days if no calendar is provided
        return self.trading_calendar.loc[date, "is_trading_day"]

    def get_asset_name(self, instrument: str) -> str:
        """
        Get the full asset name for a given instrument symbol.
        """
        if self.asset_name_map is None:
            return instrument
        return self.asset_name_map.get(instrument, instrument)

    # For CrossValidation & Walk-Forward -------------------------------------------

    def slice_data(self, date_range: Any) -> "PortfolioData":
        """
        Slice the data based on the given date range, used for cross-validation

        Args:
                date_range: slice or list of dates

        Returns:
                PortfolioData object with sliced data
        """
        if isinstance(date_range, slice):
            start = self._coerce_timestamp_to_index_tz(
                date_range.start,
                self.net_asset_value.index,
            )
            stop = self._coerce_timestamp_to_index_tz(
                date_range.stop,
                self.net_asset_value.index,
            )
            sliced_nav = self.net_asset_value.loc[start:stop]
            sliced_weights = self.weights.loc[start:stop] if self.weights is not None else None
            sliced_positions = (
                self.positions.loc[start:stop] if self.positions is not None else None
            )
            sliced_position_values = (
                self.position_values.loc[start:stop] if self.position_values is not None else None
            )
            sliced_exposure_values = (
                self.exposure_values.loc[start:stop] if self.exposure_values is not None else None
            )
            sliced_exposure_weights = (
                self.exposure_weights.loc[start:stop] if self.exposure_weights is not None else None
            )
            sliced_cash = self.cash.loc[start:stop] if self.cash is not None else None
            sliced_margin_by_instrument = (
                self.margin_by_instrument.loc[start:stop]
                if self.margin_by_instrument is not None
                else None
            )
            sliced_margin_used = (
                self.margin_used.loc[start:stop] if self.margin_used is not None else None
            )
            sliced_buying_power = (
                self.buying_power.loc[start:stop] if self.buying_power is not None else None
            )
            sliced_rebalance_flags = (
                self.rebalance_flags.loc[start:stop] if self.rebalance_flags is not None else None
            )
            sliced_rebalance_decision_flags = (
                self.rebalance_decision_flags.loc[start:stop]
                if self.rebalance_decision_flags is not None
                else None
            )
            sliced_rebalance_submission_flags = (
                self.rebalance_submission_flags.loc[start:stop]
                if self.rebalance_submission_flags is not None
                else None
            )
            sliced_rebalance_fill_flags = (
                self.rebalance_fill_flags.loc[start:stop]
                if self.rebalance_fill_flags is not None
                else None
            )
            # InstrumentData expects a tuple (start, end), not a slice
            sliced_instruments = self.instruments.slice_data((start, stop))
        else:
            sliced_nav = self.net_asset_value.loc[date_range]
            sliced_weights = self.weights.loc[date_range] if self.weights is not None else None
            sliced_positions = (
                self.positions.loc[date_range] if self.positions is not None else None
            )
            sliced_position_values = (
                self.position_values.loc[date_range] if self.position_values is not None else None
            )
            sliced_exposure_values = (
                self.exposure_values.loc[date_range] if self.exposure_values is not None else None
            )
            sliced_exposure_weights = (
                self.exposure_weights.loc[date_range] if self.exposure_weights is not None else None
            )
            sliced_cash = self.cash.loc[date_range] if self.cash is not None else None
            sliced_margin_by_instrument = (
                self.margin_by_instrument.loc[date_range]
                if self.margin_by_instrument is not None
                else None
            )
            sliced_margin_used = (
                self.margin_used.loc[date_range] if self.margin_used is not None else None
            )
            sliced_buying_power = (
                self.buying_power.loc[date_range] if self.buying_power is not None else None
            )
            sliced_rebalance_flags = (
                self.rebalance_flags.loc[date_range] if self.rebalance_flags is not None else None
            )
            sliced_rebalance_decision_flags = (
                self.rebalance_decision_flags.loc[date_range]
                if self.rebalance_decision_flags is not None
                else None
            )
            sliced_rebalance_submission_flags = (
                self.rebalance_submission_flags.loc[date_range]
                if self.rebalance_submission_flags is not None
                else None
            )
            sliced_rebalance_fill_flags = (
                self.rebalance_fill_flags.loc[date_range]
                if self.rebalance_fill_flags is not None
                else None
            )
            sliced_instruments = self.instruments.slice_data(date_range)

        sliced_nav_index = self._index_as_utc(sliced_nav.index)
        instrument_index = self._index_as_utc(sliced_instruments.get_dates())
        index_checks = [sliced_nav_index.equals(instrument_index)]
        if sliced_weights is not None:
            index_checks.append(sliced_nav_index.equals(self._index_as_utc(sliced_weights.index)))
        if sliced_positions is not None:
            index_checks.append(sliced_nav_index.equals(self._index_as_utc(sliced_positions.index)))
        if sliced_position_values is not None:
            index_checks.append(
                sliced_nav_index.equals(self._index_as_utc(sliced_position_values.index))
            )
        if sliced_exposure_values is not None:
            index_checks.append(
                sliced_nav_index.equals(self._index_as_utc(sliced_exposure_values.index))
            )
        if sliced_exposure_weights is not None:
            index_checks.append(
                sliced_nav_index.equals(self._index_as_utc(sliced_exposure_weights.index))
            )
        if sliced_cash is not None:
            index_checks.append(sliced_nav_index.equals(self._index_as_utc(sliced_cash.index)))
        if sliced_margin_by_instrument is not None:
            index_checks.append(
                sliced_nav_index.equals(self._index_as_utc(sliced_margin_by_instrument.index))
            )
        if sliced_margin_used is not None:
            index_checks.append(
                sliced_nav_index.equals(self._index_as_utc(sliced_margin_used.index))
            )
        if sliced_buying_power is not None:
            index_checks.append(
                sliced_nav_index.equals(self._index_as_utc(sliced_buying_power.index))
            )
        for sliced_flags in (
            sliced_rebalance_flags,
            sliced_rebalance_decision_flags,
            sliced_rebalance_submission_flags,
            sliced_rebalance_fill_flags,
        ):
            if sliced_flags is not None:
                index_checks.append(sliced_nav_index.equals(self._index_as_utc(sliced_flags.index)))
        if not all(index_checks):
            raise ValueError("Inconsistent date ranges after slicing")

        from backtester.portfolio.accounting.ledger import valuation_summary

        return PortfolioData(
            instruments=sliced_instruments,
            net_asset_value=sliced_nav,
            weights=sliced_weights,
            positions=sliced_positions,
            position_values=sliced_position_values,
            exposure_values=sliced_exposure_values,
            exposure_weights=sliced_exposure_weights,
            input_weights=self.input_weights,
            rebalance_flags=sliced_rebalance_flags,
            rebalance_decision_flags=sliced_rebalance_decision_flags,
            rebalance_submission_flags=sliced_rebalance_submission_flags,
            rebalance_fill_flags=sliced_rebalance_fill_flags,
            asset_name_map=self.asset_name_map,
            trading_calendar=self.trading_calendar,
            periods_per_year=self.periods_per_year,
            risk_free_rate=self.risk_free_rate,
            cash_buffer=self.cash_buffer,
            funding_profile=self.funding_profile.copy(),
            stale_mark_exposure=valuation_summary(
                self.stale_mark_exposure.get("marks", []),
                self.stale_mark_exposure.get("max_stale_exposure", 0.0),
                sliced_nav,
            ),
            missing_execution_prices=tuple(
                row
                for row in self.missing_execution_prices
                if pd.to_datetime(str(row["date"]), utc=True) in sliced_nav_index
            ),
            cash=sliced_cash,
            receivables=self.receivables.reindex(sliced_nav_index)
            if self.receivables is not None
            else None,
            margin_by_instrument=sliced_margin_by_instrument,
            margin_used=sliced_margin_used,
            buying_power=sliced_buying_power,
        )


"""
Note: In-file UnitTests have been removed. Tests now live under
quantjourney/portfolio/_tests.
"""


# Builder ----------------------------------------------------------------------
class PortfolioDataBuilder:
    @staticmethod
    def from_parts(
        *,
        instruments: "InstrumentData",
        nav: pd.Series,
        weights: pd.DataFrame | None = None,
        positions: pd.DataFrame | None = None,
        position_values: pd.DataFrame | None = None,
        exposure_values: pd.DataFrame | None = None,
        exposure_weights: pd.DataFrame | None = None,
        input_weights: np.ndarray | pd.DataFrame | dict[str, float] | None = None,
        rebalance_flags: pd.Series | None = None,
        rebalance_decision_flags: pd.Series | None = None,
        rebalance_submission_flags: pd.Series | None = None,
        rebalance_fill_flags: pd.Series | None = None,
        asset_name_map: dict[str, str] | None = None,
        trading_calendar: pd.Series | None = None,
        cash_buffer: float | pd.Series = 0.05,
        cash: pd.Series | None = None,
        margin_by_instrument: pd.DataFrame | None = None,
        margin_used: pd.Series | None = None,
        buying_power: pd.Series | None = None,
        periods_per_year: int = 252,
        risk_free_rate: float | None = None,
    ) -> "PortfolioData":
        return PortfolioData(
            instruments=instruments,
            net_asset_value=nav,
            input_weights=input_weights,
            rebalance_flags=rebalance_flags,
            rebalance_decision_flags=rebalance_decision_flags,
            rebalance_submission_flags=rebalance_submission_flags,
            rebalance_fill_flags=rebalance_fill_flags,
            asset_name_map=asset_name_map,
            trading_calendar=trading_calendar,
            weights=weights,
            positions=positions,
            position_values=position_values,
            exposure_values=exposure_values,
            exposure_weights=exposure_weights,
            cash_buffer=cash_buffer,
            cash=cash,
            margin_by_instrument=margin_by_instrument,
            margin_used=margin_used,
            buying_power=buying_power,
            periods_per_year=periods_per_year,
            risk_free_rate=risk_free_rate,
        )
