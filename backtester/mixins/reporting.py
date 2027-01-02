"""
ReportingMixin — performance analysis, metadata, blotter, summary
===================================================================

Extracted from core.py to keep the Backtester class focused on the
strategy pipeline (data → signals → weights → positions → performance).

All methods expect the host class to have the attributes set by
Backtester.__init__ (portfolio_data, instruments_data, blotter, etc.).

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

import hashlib
import inspect
import json
import logging
import math
import numbers
import os
import platform
import sys
import time
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtester.version import METRIC_SCHEMA
from backtester.version import __version__ as BACKTESTER_VERSION

try:
    from backtester.utils.logger import logger
except Exception:
    logger = logging.getLogger("backtester")


@lru_cache(maxsize=1)
def _versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "quantjourney-bt": BACKTESTER_VERSION}
    for name in (
        "numpy",
        "pandas",
        "scipy",
        "quantjourney-ti",
        "optuna",
        "pyarrow",
        "pydantic",
        "httpx",
        "requests",
        "matplotlib",
        "seaborn",
        "python-dateutil",
        "questionary",
        "rich",
        "psutil",
    ):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            continue
    return versions


def _evidence(value: Any) -> Any:
    """Use stable input values. Never dump a live model or transport object."""
    if isinstance(value, Enum):
        return _evidence(value.value)
    if isinstance(value, (Decimal, datetime, pd.Timedelta)):
        return str(value)
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return {
            "sha256": hashlib.sha256(
                value.to_csv(float_format="%.17g", lineterminator="\n").encode()
            ).hexdigest()
        }
    if isinstance(value, (np.ndarray, pd.Index)):
        return _evidence(value.tolist())
    if isinstance(value, np.generic):
        return _evidence(value.item())
    if isinstance(value, Mapping):
        return {str(k): _evidence(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_evidence(v) for v in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    from backtester.risk.base import RiskModelChain

    kind = f"{type(value).__module__}.{type(value).__qualname__}"
    if isinstance(value, RiskModelChain):
        return dict(model=kind, parameters=_evidence(value._models))
    if is_dataclass(value) and not isinstance(value, type):
        return dict(
            model=kind,
            parameters={
                f.name: _evidence(getattr(value, f.name))
                for f in fields(value)
                if f.init and not f.name.startswith("_")
            },
        )
    return dict(model=kind, parameters="undeclared")


def _manifest(model: Any, metadata: dict[str, Any]) -> dict[str, Any]:
    from backtester.research.audit import _configuration, fingerprint

    data = getattr(model, "_api_response", None) or {}
    local = metadata.get("local_data") or {}
    payload = {
        k: data[k]
        for k in (
            "prices",
            "metrics",
            "parameters",
            "nav",
            "fundamentals",
            "instrument_names",
            "instrument_specs",
            "contract_specs",
        )
        if k in data
    }
    dataset = local.get("sha256")
    if not dataset and payload:
        try:
            dataset = fingerprint(payload)
        except (ValueError, TypeError):
            dataset = fingerprint(_evidence(payload))
    if not dataset:
        source = getattr(getattr(model, "instruments_data", None), "prices", None)
        if isinstance(source, pd.DataFrame):
            dataset = _evidence(source)["sha256"]
    try:
        code = inspect.getsource(type(model))
        path = inspect.getsourcefile(type(model))
        if path and Path(path).is_file():
            code = Path(path).read_text(encoding="utf-8")
        source_sha256 = hashlib.sha256(code.encode()).hexdigest()
    except (OSError, TypeError):
        source_sha256 = None
    engine = getattr(model, "fill_engine", None)
    events = getattr(model, "equity_events", None)
    membership = getattr(model, "_membership", None)
    if membership is None:
        membership = getattr(events, "membership", None)
    universe = {
        "instruments": metadata["instruments"],
        "membership": _evidence(membership),
        "expected_sessions": _evidence(getattr(model, "expected_sessions", None)),
    }
    settings = {
        k: metadata[k]
        for k in (
            "price_basis",
            "membership",
            "units",
            "max_stale_exposure",
            "cost_profile",
            "bps",
            "cash_buffer",
            "gross_scaler",
            "allow_leverage",
            "allow_unlimited_margin",
            "weight_execution",
            "fill_at",
            "max_position_size",
            "volume_participation",
            "execution_mode",
            "backtest_period",
            "initial_capital",
            "risk_free_rate",
            "strategy_name",
            "strategy_type",
            "base_currency",
            "granularity",
            "cash_yield_annual",
            "transport",
            "data_source",
            "benchmark",
        )
    }
    if getattr(model, "_equity_symbols", None):
        settings["equity_symbols"] = sorted(model._equity_symbols)
    if metadata["execution_mode"] == "orders":
        settings["cash_buffer"] = model._json_safe(getattr(model, "cash_buffer", None))
    settings.update(
        fundamentals=getattr(getattr(model, "_fundamental_data", None), "digest", None),
        max_data_age_days=getattr(model, "_age", getattr(model, "_max_data_age_days", None)),
        external_observations=getattr(
            getattr(model, "_observation_data", None), "metadata", {}
        ).get("sha256"),
        seed=getattr(model, "seed", None),
        strategy_parameters=getattr(model, "strategy_parameters", {}),
        risk_free_rate_source=getattr(model, "_risk_free_rate_source", None),
        QJ_SAMPLE_DATA=getattr(model, "_sample_override", False),
        funding_profile=metadata["funding_profile"],
        risk_model=getattr(model, "_risk_model", None),
        rebalance_policy=getattr(model, "_rebalance_policy", None),
        equity_events=events,
        benchmark_returns=getattr(model, "_benchmark_returns", None),
    )
    for k in (
        "funding_policy",
        "min_trade_value",
        "weight_cost_model",
        "financing",
        "indicators_config",
        "contract_specs",
    ):
        settings[k] = getattr(model, k, None)
    for k in ("commission", "slippage", "volume_lookback", "expected_open_volume_fraction"):
        settings[k] = getattr(engine, k, None)
    config = _configuration(_evidence(settings))
    return dict(
        source_sha256=source_sha256,
        dataset_sha256=dataset,
        universe_sha256=fingerprint(universe),
        configuration=config,
        configuration_sha256=fingerprint(config),
        dependencies=_versions().copy(),
    )


class ReportingMixin:
    """Performance analysis, metadata, blotter utilities, and print_summary."""

    # ─────────────────────────────────────────────────────────────────
    # Performance Analysis
    # ─────────────────────────────────────────────────────────────────

    async def _generate_strategy_analysis(self) -> None:
        """Generate performance reports using StrategyPerformanceAnalysis."""
        try:
            from backtester.engines import StrategyPerformanceAnalysis

            spa = StrategyPerformanceAnalysis(
                config={
                    "show_text_reports": self._show_text_reports,
                    "save_text_reports": self._save_text_reports,
                    "save_portfolio_plots": self._save_portfolio_plots,
                    "show_portfolio_plots": self._show_portfolio_plots,
                    "save_instrument_plots": self._save_instrument_plots,
                    "show_instrument_plots": self._show_instrument_plots,
                    "theme_plots": self._theme_plots,
                    "dpi": self._plot_dpi,
                    "reports_directory": self._reports_directory,
                    "benchmark": self._benchmark,
                    "local_data": getattr(self, "_local_data_input", None) is not None,
                    "reporting_frequency": getattr(self, "_reporting_frequency", "daily"),
                },
                portfolio_data=self.portfolio_data,
                instruments_data=self.instruments_data,
                data_connector=None,
                sdk_client=self._sdk_client,
                strategy_name=self.strategy_name,
                strategy_type=self.strategy_type,
                base_currency=self.base_currency,
                backtest_period=self.backtest_period,
                initial_capital=self.initial_capital,
            )
            # Build strategy parameters for the appendix
            strategy_params = self._build_strategy_params()

            # Get strategy source code
            strategy_code = ""
            try:
                import inspect

                strategy_code = inspect.getsource(self.__class__)
            except Exception:
                pass

            await spa.generate_strategy_performance_analysis(
                portfolio_data=self.portfolio_data,
                instruments_data=self.instruments_data,
                blotter=self.blotter,
                strategy_parameters=strategy_params,
                strategy_code=strategy_code,
                fill_engine=self.fill_engine,
            )
        except Exception as e:
            logger.warning(f"[Backtester] Performance analysis skipped: {e}")
            if getattr(self, "_strict_reporting", False):
                raise

    def _build_strategy_params(self) -> dict[str, str]:
        """Build the strategy parameters dict for reports/appendix."""
        params = {
            "Backtester Version": BACKTESTER_VERSION,
            "Strategy Name": self.strategy_name,
            "Strategy Type": self.strategy_type,
            "Instruments": ", ".join(self.instruments),
            "Backtest Period": f"{self.backtest_period.start} to {self.backtest_period.end}",
            "Initial Capital": f"${self.initial_capital:,.0f}",
            "Base Currency": self.base_currency,
            "Data Source": self._source,
            "Granularity": self._granularity,
            "Max Position Size": f"{self.max_position_size:.0%}",
            "Rebalance Policy": str(self._rebalance_policy),
        }
        # Add rebalance stats if available
        if hasattr(self, "_rebalance_stats"):
            rs = self._rebalance_stats
            params["Rebalance Count"] = str(rs.get("rebalance_count", "-"))
            params["Avg Days Between Rebal"] = f"{rs.get('avg_days_between', 0):.1f}"
            if rs.get("tracking_error_count", 0):
                params["TE Triggers"] = str(rs["tracking_error_count"])
            if rs.get("partial_positions_saved", 0):
                params["Partial Positions Saved"] = str(rs["partial_positions_saved"])
        if self.indicators_config:
            for ind in self.indicators_config:
                fn = ind.get("function", "?")
                ind_params = ind.get("params", {})
                params[f"Indicator: {fn}"] = str(ind_params)
        return params

    # ─────────────────────────────────────────────────────────────────
    # Run Metadata
    # ─────────────────────────────────────────────────────────────────

    async def _archive_strategy_data(self) -> None:
        """Write run metadata."""
        try:
            metadata_started = time.perf_counter()
            metadata_folder = Path(self._reports_directory) / self.strategy_name
            metadata_folder.mkdir(parents=True, exist_ok=True)

            metadata = self._build_run_metadata()
            self._run_manifest = metadata["manifest"]
            metadata_seconds = time.perf_counter() - metadata_started
            timings = dict(metadata.get("timings_seconds") or {})
            timings["metadata_seconds"] = metadata_seconds
            if "total_before_metadata_seconds" in timings:
                timings["total_seconds"] = (
                    timings["total_before_metadata_seconds"] + metadata_seconds
                )
            metadata["timings_seconds"] = timings

            metadata_path = metadata_folder / "run_metadata.json"
            with metadata_path.open("w", encoding="utf-8") as f:
                json.dump(
                    self._json_safe(metadata),
                    f,
                    indent=2,
                    sort_keys=True,
                    default=str,
                    allow_nan=False,
                )
            logger.info(f"Run metadata saved to {metadata_path}")
        except Exception as e:
            logger.warning(f"[Backtester] Metadata save skipped: {e}")
            if getattr(self, "_strict_reporting", False):
                raise

    @classmethod
    def _json_safe(cls, value: Any) -> Any:
        """Convert run metadata to strict JSON-compatible values."""
        if isinstance(value, pd.Series):
            return cls._json_safe(value.to_dict())
        if isinstance(value, dict):
            return {str(key): cls._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [cls._json_safe(item) for item in value]
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            return int(value)
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            number = float(value)
            if math.isnan(number) or math.isinf(number):
                return None
            return number
        return value

    def _build_run_metadata(self) -> dict[str, Any]:
        """Build machine-readable metadata saved next to report results."""
        benchmark = getattr(self, "_benchmark", {}) or {}
        risk = getattr(self, "pre_trade_risk", None)
        direct = getattr(self, "execution_mode", None) == "orders"
        targets = (
            getattr(self, "execution_mode", None) == "weights"
            and getattr(self, "weight_execution", None) == "orders"
        )
        profile = (
            risk.funding_profile()
            if (direct or targets) and risk is not None and hasattr(risk, "funding_profile")
            else {"profile": "unknown" if direct or targets else "weight_account"}
        )
        profile = getattr(getattr(self, "portfolio_data", None), "funding_profile", None) or profile
        period = getattr(self, "backtest_period", None)
        cash = getattr(getattr(self, "portfolio_data", None), "cash", None)
        rate = float(getattr(self, "cash_yield_annual", 0))
        no_credit = None
        if isinstance(cash, pd.Series) and len(cash):
            no_credit = int((cash.iloc[:-1] <= 0).sum()) if rate else len(cash) - 1
        buffer = getattr(
            getattr(self, "portfolio_data", None), "cash_buffer", getattr(self, "cash_buffer", None)
        )
        weight_model = getattr(self, "weight_cost_model", None)
        commission = getattr(getattr(self, "fill_engine", None), "commission", None)
        positions = getattr(getattr(self, "portfolio_data", None), "positions", None)
        opening = None
        if isinstance(positions, pd.DataFrame):
            opening = int((~positions.ne(0).any(axis=1).cummax()).sum())
        metadata = {
            "initial_cash_sessions": opening,
            "units": "raw" if getattr(self, "price_basis", None) == "raw" else "adjusted",
            "cost_profile": getattr(self, "cost_profile", None),
            "bps": getattr(
                commission, "bps", 0 if getattr(self, "cost_profile", None) == "zero" else None
            )
            if direct or targets
            else getattr(weight_model, "total_bps", None),
            "cash_buffer": None if direct else self._json_safe(buffer),
            "gross_scaler": None if direct or buffer is None else self._json_safe(1.0 - buffer),
            "allow_leverage": getattr(self, "allow_leverage", False),
            "allow_unlimited_margin": getattr(self, "allow_unlimited_margin", False),
            "risk_diagnostics": getattr(self, "_risk_diagnostics", {}),
            "max_stale_exposure": getattr(self, "max_stale_exposure", 0.0),
            "stale_mark_exposure": getattr(
                getattr(self, "portfolio_data", None), "stale_mark_exposure", {}
            ),
            "missing_execution_prices": getattr(
                getattr(self, "portfolio_data", None), "missing_execution_prices", ()
            ),
            "annualization": {"basis": "calendar", "minimum_sessions": 20},
            "frozen_allocation": "no_upscaling",
            "limit_violations": {
                k: v
                for k, v in getattr(self, "_rebalance_stats", {}).items()
                if k.endswith("_limit_violation")
            },
            "backtester_version": BACKTESTER_VERSION,
            "schema_version": METRIC_SCHEMA,
            "carry_model": "none",
            "weight_execution": getattr(self, "weight_execution", None),
            "fill_at": getattr(getattr(self, "fill_engine", None), "fill_at", None),
            "max_position_size": getattr(self, "_target_cap", None),
            "volume_participation": getattr(
                getattr(self, "fill_engine", None), "max_volume_participation", None
            ),
            "cash_reserve": self._json_safe(
                None
                if direct
                else getattr(getattr(self, "portfolio_data", None), "cash_buffer", None)
            ),
            "funding_policy": getattr(self, "funding_policy", "conservative") if targets else None,
            "funding_profile": profile,
            "price_basis": getattr(self, "price_basis", None),
            "transport": "local"
            if getattr(self, "_local_data_input", None) is not None
            else "sample"
            if getattr(self, "_source", None) == "sample"
            else "QJ /bt/prepare",
            "package_name": "quantjourney-bt",
            "strategy_name": getattr(self, "strategy_name", None),
            "strategy_type": getattr(self, "strategy_type", None),
            "base_currency": getattr(self, "base_currency", None),
            "initial_capital": getattr(self, "initial_capital", None),
            "cash_yield_annual": rate,
            "risk_free_rate": getattr(self, "_risk_free_rate", None),
            "cash_yield_day_count": "ACT/365 Fixed",
            "cash_intervals_without_credit": no_credit,
            "financing_model": profile.get("financing_model", "none"),
            "borrow_model": profile.get("borrow_model", "none"),
            "instruments": list(getattr(self, "instruments", []) or []),
            "backtest_period": {
                "start": getattr(period, "start", None),
                "end": getattr(period, "end", None),
            },
            "data_source": getattr(self, "_source", None),
            "membership": "dated"
            if getattr(self, "_membership", None) is not None
            else "unverified_fixed_universe",
            "local_data": getattr(self, "_local_data_metadata", None),
            "granularity": getattr(self, "_granularity", None),
            "execution_mode": getattr(self, "execution_mode", None),
            "rebalance_policy": str(getattr(self, "_rebalance_policy", "")),
            "reporting_frequency": getattr(self, "_reporting_frequency", None),
            "theme_plots": getattr(self, "_theme_plots", None),
            "plot_dpi": getattr(self, "_plot_dpi", None),
            "benchmark": {
                "symbol": benchmark.get("symbol"),
                "name": benchmark.get("name"),
            },
            "session_id": getattr(self, "session_id", None),
            "dataset_id": getattr(self, "dataset_id", None),
            "strict_reporting": getattr(self, "_strict_reporting", False),
            "strict_data_fetch": getattr(self, "_strict_data_fetch", False),
            "quiet": getattr(self, "_quiet", False),
            "no_reports": getattr(self, "_no_reports", False),
            "python": {
                "version": sys.version.split()[0],
                "implementation": platform.python_implementation(),
                "platform": platform.platform(),
            },
            "runtime_options": {
                "QJ_LOG_LEVEL": os.environ.get("QJ_LOG_LEVEL", "INFO"),
                "QJ_QUIET": os.environ.get("QJ_QUIET", "0"),
                "QJ_NO_REPORTS": os.environ.get("QJ_NO_REPORTS", "0"),
                "QJ_PLOT_DPI": os.environ.get("QJ_PLOT_DPI"),
                "QJ_REPORTING_FREQUENCY": os.environ.get("QJ_REPORTING_FREQUENCY"),
            },
            "timings_seconds": dict(getattr(self, "_timings", {}) or {}),
            "run_started_at": getattr(self, "_run_started_at", None),
            "metadata_generated_at": datetime.now(UTC).isoformat(),
        }
        metadata["manifest"] = _manifest(self, metadata)
        return metadata

    # ─────────────────────────────────────────────────────────────────
    # Blotter Utilities
    # ─────────────────────────────────────────────────────────────────

    def save_blotter_csv(self, output_dir: str | None = None) -> str | None:
        """Save blotter trades to CSV. Returns the file path or None."""
        if self.blotter is None or not self.blotter.trades:
            logger.info("[Backtester] No blotter trades to save.")
            return None
        from pathlib import Path

        out = Path(output_dir) if output_dir else Path(self._reports_directory) / self.strategy_name
        out.mkdir(parents=True, exist_ok=True)
        csv_path = str(out / "blotter_trades.csv")
        self.blotter.save_trades_to_csv(csv_path)
        logger.info(f"[Backtester] Blotter trades saved to {csv_path}")
        return csv_path

    def generate_blotter_plots(self, output_dir: str | None = None) -> None:
        """Blotter plot pack is not included in this package."""
        logger.info("[Backtester] Blotter plot pack is not included in this package.")

    # ─────────────────────────────────────────────────────────────────
    # Quick Summary
    # ─────────────────────────────────────────────────────────────────

    def print_summary(self) -> None:
        """Print a quick summary of the backtest results."""
        if self.portfolio_data is None:
            print("No data yet — run run_strategy() first")
            return

        nav = self.portfolio_data.net_asset_value
        ret = self.portfolio_data.returns
        dd = self.portfolio_data.drawdown

        print(f"\n{'=' * 60}")
        print(f"  Strategy: {self.strategy_name}")
        print(f"  Backtester: v{BACKTESTER_VERSION}")
        print(f"  Period:   {nav.index[0].date()} → {nav.index[-1].date()}")
        print(f"  Assets:   {', '.join(self.instruments)}")
        print(f"{'─' * 60}")
        print(f"  Initial NAV:  ${self.initial_capital:>14,.2f}")
        print(f"  Final NAV:    ${nav.iloc[-1]:>14,.2f}")
        valuation = getattr(getattr(self, "portfolio_data", None), "stale_mark_exposure", {})
        if valuation.get("blocked"):
            print(f"  Unverified metrics. {valuation.get('reason')}")
            return
        print(f"  Total Return: {((nav.iloc[-1] / nav.iloc[0]) - 1) * 100:>13.2f}%")
        periods_per_year = max(int(getattr(self.portfolio_data, "periods_per_year", 252)), 1)
        print(f"  Ann. Volatility: {ret.std() * np.sqrt(periods_per_year) * 100:>10.2f}%")
        if dd is not None:
            print(f"  Max Drawdown: {dd.min() * 100:>13.2f}%")
        if self.portfolio_data.sharpe_ratio is not None:
            print(f"  Sharpe Ratio: {float(self.portfolio_data.sharpe_ratio):>13.4f}")
        timings = getattr(self, "_timings", {}) or {}
        if timings:
            print(f"{'─' * 60}")
            print(f"  Runtime Total: {timings.get('total_seconds', 0.0):>12.2f}s")
            print(f"  Data Fetch:    {timings.get('data_fetch_seconds', 0.0):>12.2f}s")
            print(f"  Data Prep:     {timings.get('data_processing_seconds', 0.0):>12.2f}s")
            print(f"  Calculation:   {timings.get('calculation_seconds', 0.0):>12.2f}s")
            if "reporting_seconds" in timings:
                print(f"  Reporting:     {timings.get('reporting_seconds', 0.0):>12.2f}s")
        # Rebalance stats
        if hasattr(self, "_rebalance_stats"):
            rs = self._rebalance_stats
            print(f"{'─' * 60}")
            print(f"  Rebalance Policy: {self._rebalance_policy}")
            print(f"  Rebalances:   {rs['rebalance_count']:>13d}")
            print(f"  Avg Days Btw: {rs['avg_days_between']:>13.1f}")
            if rs.get("drift_count", 0):
                print(f"  Drift Trigr:  {rs['drift_count']:>13d}")
            if rs.get("tracking_error_count", 0):
                print(f"  TE Triggers:  {rs['tracking_error_count']:>13d}")
            if rs.get("circuit_breaker_count", 0):
                print(f"  CB Triggers:  {rs['circuit_breaker_count']:>13d}")
            if rs.get("partial_positions_saved", 0):
                print(f"  Partial Saved:{rs['partial_positions_saved']:>13d}")
        print(f"{'=' * 60}\n")
