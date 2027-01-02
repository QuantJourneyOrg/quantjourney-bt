"""
Portfolio Calculations Facade - Thin Adapter Over calc/*
--------------------------------------------------------

This module provides a thin facade over PortfolioData, delegating analytics
to pure functions in quantjourney.portfolio.calc. It keeps orchestration
and config handling near data containers and leaves math to the calc layer.

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from backtester.portfolio.calc import returns as calc_returns
from backtester.portfolio.calc import risk as calc_risk
from backtester.portfolio.config import CalcConfig, get_default_config, resolve_risk_free_rate
from backtester.portfolio.instr_calc import InstrumentCalculations
from backtester.portfolio.portf_data import PortfolioData


class MetricStatus(Enum):
    SUCCESS = "SUCCESS"
    WARNING = "WARNING"
    FAILED = "FAILED"
    ERROR = "ERROR"


@dataclass
class ValidationResult:
    status: MetricStatus
    message: str
    data: Any
    details: dict[str, Any] | None = None


class ReturnMethod(Enum):
    SIMPLE = "simple"
    LOG = "log"
    EXCESS = "excess"


class TimeFrame(Enum):
    DAILY = "D"
    WEEKLY = "W"
    MONTHLY = "ME"
    QUARTERLY = "QE"
    YEARLY = "YE"
    MTD = "MTD"
    QTD = "QTD"
    YTD = "YTD"


class PortfolioCalculations:
    """Thin facade over PortfolioData delegating to calc.* modules."""

    def __init__(self, portfolio_data: PortfolioData, *, config: CalcConfig | None = None) -> None:
        self._portfolio_data = portfolio_data
        if config is None:
            config = get_default_config()
            portfolio_rate = getattr(portfolio_data, "risk_free_rate", None)
            if portfolio_rate is not None:
                config = config.model_copy(update={"risk_free_rate_annual": portfolio_rate})
            periods_per_year = getattr(portfolio_data, "periods_per_year", None)
            if periods_per_year is not None:
                config = config.model_copy(update={"days_per_year": max(int(periods_per_year), 1)})
        self._config = config
        self.trading_days = int(self._config.days_per_year)
        self.risk_free_rate = resolve_risk_free_rate(
            self._config.risk_free_rate_annual, getattr(portfolio_data, "risk_free_rate", None)
        )

    # Accessors --------------------------------------------------------
    @property
    def returns(self) -> pd.Series:
        return self._portfolio_data.returns

    @property
    def metric_returns(self) -> pd.Series:
        """Observed returns used for metrics, excluding display-only first zero."""
        r = getattr(self._portfolio_data, "returns_for_metrics", None)
        if r is None:
            r = self._portfolio_data.returns
        return r.replace([np.inf, -np.inf], np.nan).dropna()

    @property
    def weights(self) -> pd.DataFrame | pd.Series | None:
        return self._portfolio_data.weights

    # Back-compat helpers for plotting layer ---------------------------
    @property
    def portfolio_data(self) -> PortfolioData:
        """Expose underlying data for code expecting .portfolio_data."""
        return self._portfolio_data

    @property
    def instrument_calculations(self) -> InstrumentCalculations:
        """Provide InstrumentCalculations built from underlying instruments."""
        return InstrumentCalculations(self._portfolio_data.instruments)

    @property
    def drawdowns(self) -> pd.Series:
        """Expose drawdowns series for compatibility with plotting code."""
        return self.compute_drawdowns()

    @staticmethod
    def _normalize_time_index_like(
        obj: pd.Series | pd.DataFrame,
        target_index: pd.Index,
    ) -> pd.Series | pd.DataFrame:
        out = obj.copy()
        if not isinstance(out.index, pd.DatetimeIndex):
            out.index = pd.to_datetime(out.index)
        if isinstance(target_index, pd.DatetimeIndex) and target_index.tz is not None:
            out.index = (
                out.index.tz_convert(target_index.tz)
                if out.index.tz is not None
                else out.index.tz_localize(target_index.tz)
            )
        elif isinstance(out.index, pd.DatetimeIndex) and out.index.tz is not None:
            out.index = out.index.tz_localize(None)
        return out

    # Validation -------------------------------------------------------
    def _validate_portfolio_data(self) -> ValidationResult:
        if self._portfolio_data is None:
            return ValidationResult(
                MetricStatus.FAILED,
                "Missing portfolio data",
                {"error": "Portfolio data not provided"},
            )
        if self.returns is None or len(self.returns) == 0:
            return ValidationResult(
                MetricStatus.FAILED, "Empty return series", {"error": "No return data"}
            )
        if len(self.returns) < self.trading_days:
            return ValidationResult(
                MetricStatus.WARNING,
                "Limited data history",
                {"warning": "Less than 1 year of data"},
            )
        if self.weights is not None:
            w = self.weights
            if isinstance(w, pd.DataFrame):
                s = w.sum(axis=1).iloc[-1]
            else:
                s = w.sum()
            if not np.isclose(s, 1.0, rtol=1e-3):
                return ValidationResult(
                    MetricStatus.WARNING, "Weights don't sum to 1", {"warning": f"Sum: {s}"}
                )
        return ValidationResult(
            MetricStatus.SUCCESS, "Validation passed", {"message": "All checks completed"}
        )

    # Returns ----------------------------------------------------------
    def compute_returns(self, method: str = "simple") -> pd.Series:
        r = self.metric_returns
        if method == "simple":
            return r
        elif method == "log":
            return np.log1p(r)
        else:
            raise ValueError(f"Invalid return method: {method}")

    def compute_cumulative_returns(self, starting_value: float = 1.0) -> dict[str, Any]:
        if len(self.returns) == 0:
            return {
                "status": MetricStatus.ERROR.value,
                "message": "Insufficient data",
                "data": None,
            }
        cum = starting_value * (1 + self.returns).cumprod()
        return {
            "status": MetricStatus.SUCCESS.value,
            "cumulative_returns": cum,
            "total_return": cum.iloc[-1] - starting_value,
            "annualized_return": self.compute_annualized_return(),
            "annualization_reason": "Fewer than 20 sessions"
            if pd.DatetimeIndex(self.metric_returns.index).normalize().nunique() < 20
            else None,
            "session_annualized_return": calc_returns.compute_annualized_returns(
                self.metric_returns.to_frame(), days_per_year=self.trading_days
            ).iloc[0]
            if pd.DatetimeIndex(self.metric_returns.index).normalize().nunique() >= 20
            else np.nan,
        }

    def compute_periodic_returns(
        self, period: str = "ME", method: str = "compound"
    ) -> dict[str, Any]:
        if len(self.returns) == 0:
            return {
                "status": MetricStatus.ERROR.value,
                "message": "Insufficient data",
                "data": None,
            }
        r = self.returns.dropna().sort_index()
        if method == "compound":
            periodic = (1 + r).resample(period).prod() - 1
        else:
            periodic = r.resample(period).sum()

        def _period_return(start=None, periods: int | None = None) -> float:
            if start is not None:
                window = r.loc[start:]
            elif periods is not None:
                if len(r) < periods:
                    return np.nan
                window = r.iloc[-periods:]
            else:
                window = r
            if window.empty:
                return np.nan
            return float((1 + window).prod() - 1)

        def _annualized_trailing(periods: int) -> float:
            trailing = _period_return(periods=periods)
            if not np.isfinite(trailing):
                return np.nan
            return float((1 + trailing) ** (self.trading_days / periods) - 1)

        latest = r.index[-1]
        current_month_start = latest.replace(day=1)
        current_quarter_month = ((latest.month - 1) // 3) * 3 + 1
        current_quarter_start = latest.replace(month=current_quarter_month, day=1)
        current_year_start = latest.replace(month=1, day=1)
        nav = (1 + r).cumprod()
        ath = float(nav.max())
        drawdown_from_ath = float(nav.iloc[-1] / ath - 1) if ath > 0 else np.nan
        periods_per_year = max(int(self.trading_days), 1)

        statistics = {
            "MTD": _period_return(start=current_month_start),
            "QTD": _period_return(start=current_quarter_start),
            "YTD": _period_return(start=current_year_start),
            "1Y": _period_return(periods=periods_per_year),
            "3Y": _annualized_trailing(periods_per_year * 3),
            "5Y": _annualized_trailing(periods_per_year * 5),
            "ITD": _period_return(),
            "ATH Value": ath,
            "Drawdown from ATH (%)": drawdown_from_ath,
        }

        return {
            "status": MetricStatus.SUCCESS.value,
            "periodic_returns": periodic,
            "statistics": statistics,
        }

    # Risk & Ratios ----------------------------------------------------
    def compute_drawdowns(self) -> pd.Series:
        dd = calc_risk.compute_drawdowns(self.returns.to_frame())
        return dd.iloc[:, 0]

    def compute_max_drawdown(self) -> float:
        return calc_risk.compute_max_drawdown(self.returns.to_frame()).iloc[0]

    def compute_sharpe_ratio(
        self, risk_free_rate: float | None = None, annualize: bool = True
    ) -> float:
        risk_free_rate = resolve_risk_free_rate(risk_free_rate, self.risk_free_rate)
        sr = calc_risk.sharpe_ratio(
            self.metric_returns.to_frame(),
            risk_free_rate=risk_free_rate,
            days_per_year=self.trading_days,
            annualize=annualize,
        )
        return float(sr.iloc[0])

    def compute_sortino_ratio(
        self,
        risk_free_rate: float | None = None,
        target_return: float = 0.0,
        annualize: bool = True,
    ) -> float:
        risk_free_rate = resolve_risk_free_rate(risk_free_rate, self.risk_free_rate)
        adjusted = self.metric_returns - ((risk_free_rate + target_return) / self.trading_days)
        downside = adjusted[adjusted < 0]
        if adjusted.nunique() <= 1 or len(downside) == 0:
            return np.nan
        downside_std = np.sqrt((downside**2).sum() / len(adjusted))
        if downside_std == 0:
            return np.nan
        ratio = adjusted.mean() / downside_std
        if annualize:
            ratio *= np.sqrt(self.trading_days)
        return float(ratio)

    # Turnover & Exposure ----------------------------------------------
    def compute_gross_weight_change(self) -> pd.Series:
        """Gross weight churn: sum(abs(diff(weights))) per date."""
        w = self.weights
        if w is None or len(w) == 0:
            return pd.Series(dtype=float)
        df = w.to_frame() if isinstance(w, pd.Series) else w
        return df.diff().abs().sum(axis=1).fillna(0.0)

    def compute_half_weight_change(self) -> pd.Series:
        """Half the absolute weight changes, including passive price drift."""
        return self.compute_gross_weight_change() / 2.0

    def compute_turnover(self) -> pd.Series:
        """Deprecated alias for half-weight change. This can include passive drift."""
        warnings.warn(
            "compute_turnover() measures weight changes including drift. "
            "Use compute_half_weight_change() or compute_advanced_turnover() for trading.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.compute_half_weight_change()

    # Rolling ----------------------------------------------------------
    def compute_rolling_sortino(
        self, window: int = 252, risk_free_rate: float | None = None, target_return: float = 0.0
    ) -> pd.Series:
        """Use the same annual excess target and downside RMS as full-period Sortino."""
        rate = resolve_risk_free_rate(risk_free_rate, self.risk_free_rate)
        x = self.metric_returns - (rate + target_return) / self.trading_days
        downside = (x.clip(upper=0) ** 2).rolling(window).mean().pow(0.5)
        ratio: pd.Series = x.rolling(window).mean().div(downside.where(downside > 0)) * np.sqrt(
            self.trading_days
        )

        return ratio

    def compute_annualized_return(self, returns: pd.Series | None = None) -> float:
        observed = self.metric_returns if returns is None else returns
        if pd.DatetimeIndex(observed.index).normalize().nunique() < 20:
            return np.nan
        if returns is None:
            returns = self.returns
        if len(returns) < 2 or not np.isfinite(returns).all() or (returns <= -1).any():
            return np.nan
        total_return = (1 + returns).prod() - 1
        years = (returns.index[-1] - returns.index[0]).total_seconds() / (365.25 * 86400)
        if years <= 0:
            return np.nan
        return (1 + total_return) ** (1 / years) - 1

    # ── Monthly stats ─────────────────────────────────────────────────
    # ── Period stats ──────────────────────────────────────────────────
    def compute_period_stats(self) -> dict[str, float]:
        observed = self.metric_returns
        daily_wins = (observed > 0).mean() * 100
        monthly, quarterly, yearly = (
            (1 + observed).resample(freq).prod(min_count=1).dropna() - 1
            for freq in ("ME", "QE", "YE")
        )
        return {
            "win_days": daily_wins,
            "win_month": (monthly > 0).mean() * 100,
            "win_quarter": (quarterly > 0).mean() * 100,
            "win_year": (yearly > 0).mean() * 100,
        }

    # ── Expected returns ──────────────────────────────────────────────
    # ── Advanced annualised volatility ────────────────────────────────
    def compute_advanced_annualized_volatility(
        self,
        short_window: int | None = None,
        long_window: int | None = None,
        **kwargs,
    ) -> dict[str, Any]:
        r = self.metric_returns
        annual = np.sqrt(self.trading_days)
        std_vol = r.std() * annual
        short_window = int(
            short_window or (30 if self.trading_days >= 252 else max(2, self.trading_days))
        )
        long_window = int(long_window or max(2, self.trading_days))
        short_window = max(2, short_window)
        long_window = max(2, long_window)
        rolling_short = r.rolling(short_window).std() * annual
        rolling_long = r.rolling(long_window).std() * annual
        return {
            "standard": std_vol * 100,
            "current_30d": rolling_short.iloc[-1] * 100
            if len(rolling_short.dropna()) > 0
            else np.nan,
            "historical_252d": rolling_long.iloc[-1] * 100
            if len(rolling_long.dropna()) > 0
            else np.nan,
            "peak_95th": rolling_long.quantile(0.95) * 100
            if len(rolling_long.dropna()) > 0
            else np.nan,
            "short_window": short_window,
            "long_window": long_window,
            "summary_stats": {
                "min_vol": rolling_long.min() * 100 if len(rolling_long.dropna()) > 0 else np.nan,
                "max_vol": rolling_long.max() * 100 if len(rolling_long.dropna()) > 0 else np.nan,
                "avg_vol": rolling_long.mean() * 100 if len(rolling_long.dropna()) > 0 else np.nan,
            },
        }

    def compute_advanced_calmar_ratio(self, **kwargs: Any) -> dict[str, Any]:
        ann_ret = self.compute_annualized_return()
        max_dd = abs(self.compute_max_drawdown())
        calmar = ann_ret / max_dd if max_dd > 0 else np.nan
        return {"base_calmar": calmar, "status": "success"}

    def compute_recovery_factor(self) -> float:
        """Net profit per unit of maximum monetary loss on a unit-funded account."""
        r = self.returns
        if r.empty or not np.isfinite(r).all():
            return np.nan
        path = (1 + r).cumprod()
        loss = (path.cummax().clip(lower=1) - path).max()
        return float((path.iloc[-1] - 1) / loss) if loss > 0 else np.nan

    def compute_advanced_turnover(
        self,
        trades_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Daily half of gross traded value over equity before the first trade."""
        index = self.returns.index
        if index.empty or not index.is_unique:
            raise ValueError("Expected unique valuation dates")
        implied = getattr(self._portfolio_data, "implied_trade_values", None)
        buys = pd.Series(0.0, index=index)
        sells = buys.copy()
        if implied is not None:
            if not implied.index.equals(index) or not np.isfinite(implied).all().all():
                raise ValueError("Misaligned implied trades")
            buys = implied.clip(lower=0).sum(axis=1)
            sells = -implied.clip(upper=0).sum(axis=1)
        elif trades_df is None:
            return {"status": "unavailable", "message": "No execution ledger or implied trades"}
        elif not trades_df.empty:
            from backtester.portfolio._time import normalize_time_index_like

            times = normalize_time_index_like(trades_df.set_index("Timestamp"), index).index
            if not times.isin(index).all():
                raise ValueError("Execution outside valuation calendar")
            value = pd.to_numeric(trades_df["TradeValue"]).abs()
            side = trades_df["Side"].astype(str).str.upper()
            if not np.isfinite(value).all() or not side.isin(["BUY", "SELL"]).all():
                raise ValueError("Invalid execution side or notional")
            buys = (
                value.where(side == "BUY", 0.0).groupby(times).sum().reindex(index, fill_value=0.0)
            )
            sells = (
                value.where(side == "SELL", 0.0).groupby(times).sum().reindex(index, fill_value=0.0)
            )
        gross = buys + sells
        nav = getattr(self._portfolio_data, "pre_trade_nav", None)
        if nav is None:
            nav = getattr(self._portfolio_data, "net_asset_value", None)
        if nav is None and gross.sum() == 0:
            turnover = gross
        elif (
            nav is None
            or not nav.index.equals(index)
            or not np.isfinite(nav).all()
            or (nav <= 0).any()
        ):
            return {"status": "unavailable", "message": "Missing or invalid pre-trade NAV"}
        else:
            turnover = gross.div(2 * nav)
        first = turnover[turnover > 0]
        build = float(first.iloc[0]) if len(first) else 0.0
        avg = float(turnover.mean())
        total_turnover_ratio = float(turnover.sum())
        return {
            "total_turnover_ratio": total_turnover_ratio,
            "total_turnover_pct": total_turnover_ratio * 100,
            "total_traded_notional": float(gross.sum()),
            "buy_notional": float(buys.sum()),
            "sell_notional": float(sells.sum()),
            "initial_build_ratio": build,
            "excluding_build_ratio": total_turnover_ratio - build,
            "annual_weight_change_pct": float(
                self.compute_half_weight_change().mean() * self.trading_days * 100
            )
            if self.weights is not None
            else None,
            "total_turnover": total_turnover_ratio * 100,
            "average_turnover": avg * 100,
            "avg_daily_turnover_pct": avg * 100,
            "annualized_turnover": avg * self.trading_days * 100,
            "annualized_turnover_pct": avg * self.trading_days * 100,
            "max_turnover": float(turnover.max()) * 100,
            "daily_turnover": avg * 100,
            "turnover_std": float(turnover.std()) * 100 if len(turnover) > 1 else 0,
            "source": "implied" if implied is not None else "fills",
        }
