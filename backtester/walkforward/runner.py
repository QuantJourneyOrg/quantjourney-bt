"""
FoldRunner — Command-pattern executor for a single walk-forward fold.

Runs IS and OOS phases, extracts metrics, and returns a ``FoldResult``.
Can be dispatched by the engine sequentially or in parallel.

Design: The runner operates on a *lightweight* metric-extraction path.
It uses ``PortfolioCalculations`` directly on sliced data rather than
going through the full report pipeline (which generates plots, PDFs, etc.).

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from backtester.portfolio.config import resolve_risk_free_rate
from backtester.reporting_frequency import infer_periods_per_year
from backtester.sdk.client import MissingCredentialsError
from backtester.utils.logger import logger
from backtester.walkforward.folds.base import Fold
from backtester.walkforward.result import FoldResult
from backtester.walkforward.statistics.overfit import efficiency, overfit_ratio
from backtester.walkforward.statistics.pbo import selected_trial_rank_logit


class FoldRunner:
    """
    Executes a single fold: IS metrics, OOS metrics, diagnostics.

    Without a ``backtester_factory`` the runner does NOT call Backtester
    (which would re-fetch data and run the full pipeline). Instead it
    operates on pre-computed PortfolioData by slicing to IS / OOS windows
    — slice_diagnostics mode; the "OOS" slices are still in-sample.

    When a ``backtester_factory`` IS provided (per_fold_refit mode), the
    runner re-runs the strategy per fold — optionally optimizing on the
    IS window first — and computes metrics from that fold's own NAV.
    See ``_build_fold_backtester`` for a leakage caveat that strategy
    authors must respect.
    """

    def __init__(
        self,
        fold: Fold,
        portfolio_data: Any,  # PortfolioData — avoid circular import
        *,
        blotter: Any = None,
        initial_capital: float = 100_000.0,
        risk_free_rate: float | None = None,
        backtester_factory: Callable[..., Any] | None = None,
        optimizer: Any = None,
        base_config: dict[str, Any] | None = None,
        rank_stability_trials: int | None = None,
        pbo_trials: int = 0,
    ) -> None:
        self._fold = fold
        self._portfolio_data = portfolio_data
        self._blotter = blotter
        self._initial_capital = initial_capital
        self._risk_free_rate = resolve_risk_free_rate(
            risk_free_rate, getattr(portfolio_data, "risk_free_rate", None)
        )
        self._backtester_factory = backtester_factory
        self._optimizer = optimizer
        self._base_config = dict(base_config or {})
        self._rank_stability_trials = (
            rank_stability_trials if rank_stability_trials is not None else pbo_trials
        )

    def run(self) -> FoldResult:
        """Execute fold and return FoldResult (fold_status='failed' on refit crash)."""
        portfolio_data = self._portfolio_data
        opt_meta: dict[str, Any] = {}
        if self._backtester_factory is not None:
            try:
                portfolio_data, opt_meta = self._run_fold_refit()
            except RuntimeError as exc:
                if "active event loop" in str(exc):
                    raise  # usage error — caller must use run_async()
                logger.error(f"[WalkForward] Fold {self._fold.fold_id} refit FAILED: {exc}")
                return self._failed_result(f"refit failed: {exc}")
            except Exception as exc:
                MissingCredentialsError.reraise_if_required(exc)
                logger.error(f"[WalkForward] Fold {self._fold.fold_id} refit FAILED: {exc}")
                return self._failed_result(f"refit failed: {exc}")

        return self._build_result(portfolio_data, opt_meta)

    async def run_async(self) -> FoldResult:
        """Execute fold from an active event loop and return FoldResult."""
        portfolio_data = self._portfolio_data
        opt_meta: dict[str, Any] = {}
        if self._backtester_factory is not None:
            try:
                portfolio_data, opt_meta = await self._run_fold_refit_async()
            except Exception as exc:
                MissingCredentialsError.reraise_if_required(exc)
                logger.error(f"[WalkForward] Fold {self._fold.fold_id} refit FAILED: {exc}")
                return self._failed_result(f"refit failed: {exc}")

        return self._build_result(portfolio_data, opt_meta)

    def _build_result(self, portfolio_data: Any, opt_meta: dict[str, Any]) -> FoldResult:
        if getattr(portfolio_data, "stale_mark_exposure", {}).get("blocked"):
            return self._failed_result("Unverified valuation cannot enter fold rankings")
        best_params = opt_meta.get("best_params")
        optimizer_n_evals = opt_meta.get("optimizer_n_evals")
        optimizer_best_objective = opt_meta.get("optimizer_best_objective")
        optimizer_trial_values = opt_meta.get("optimizer_trial_values")
        rank_stability_candidate_oos = opt_meta.get("rank_stability_candidate_oos")
        rank_stability_selected_logit = opt_meta.get("rank_stability_selected_logit")

        is_metrics = self._compute_metrics_for_window(
            self._fold.train_start,
            self._fold.effective_is_end,
            portfolio_data=portfolio_data,
        )
        oos_metrics = self._compute_metrics_for_window(
            self._fold.oos_start,
            self._fold.oos_end,
            portfolio_data=portfolio_data,
        )

        # Build OOS returns and NAV
        oos_returns = self._get_returns_for_window(
            self._fold.oos_start, self._fold.oos_end, portfolio_data=portfolio_data
        )
        oos_nav = (1.0 + oos_returns).cumprod() if not oos_returns.empty else pd.Series(dtype=float)

        # Diagnostics
        oos_sr = oos_metrics.get("sharpe", float("nan"))
        is_sr = is_metrics.get("sharpe", float("nan"))
        is_cagr = is_metrics.get("cagr", float("nan"))
        oos_cagr = oos_metrics.get("cagr", float("nan"))

        # Flat windows have valid returns. Excluding them would remove cash days.
        fold_failed = (
            oos_returns.empty
            or not np.isfinite([is_metrics["volatility"], oos_metrics["volatility"]]).all()
        )
        defined = np.isfinite(is_sr) and np.isfinite(oos_sr)
        or_val = overfit_ratio(is_sr, oos_sr) if defined and not fold_failed else float("nan")
        eff = efficiency(is_cagr, oos_cagr) if not fold_failed else float("nan")

        # Sanity warnings
        warnings = []
        if fold_failed:
            warnings.append(
                f"Fold {self._fold.fold_id}: FAILED — empty or insufficient "
                "NAV window; metrics are NaN and the fold is excluded from "
                "aggregates"
            )
        elif not defined:
            warnings.append(f"Fold {self._fold.fold_id}: undefined Sharpe. Return dates retained.")
        if self._backtester_factory is None:
            warnings.append(
                f"Fold {self._fold.fold_id}: slice diagnostics mode — metrics "
                "are sliced from the full-period NAV (no per-fold refit)"
            )
        if opt_meta.get("optimizer_all_failed"):
            warnings.append(
                f"Fold {self._fold.fold_id}: ALL optimizer trials failed — "
                "fold ran with base config (unoptimized)"
            )
        if oos_sr < 0:
            warnings.append(f"Fold {self._fold.fold_id}: OOS Sharpe {oos_sr:.2f} is negative")
        if or_val > 2.5:
            warnings.append(f"Fold {self._fold.fold_id}: overfit ratio {or_val:.1f} > 2.5")

        # Fingerprint for this fold
        fp = self._compute_fold_fingerprint(is_metrics, oos_metrics)

        nan = float("nan")
        return FoldResult(
            fold=self._fold,
            # IS
            is_sharpe=is_sr,
            is_cagr=is_cagr,
            is_max_dd=is_metrics.get("max_dd", nan),
            is_volatility=is_metrics.get("volatility", nan),
            is_n_trades=is_metrics.get("n_trades", 0),
            is_win_rate=is_metrics.get("win_rate", nan),
            is_profit_factor=is_metrics.get("profit_factor", nan),
            is_avg_holding_days=is_metrics.get("avg_holding_days", nan),
            is_turnover_ann=is_metrics.get("turnover_ann", nan),
            # OOS
            oos_sharpe=oos_sr,
            oos_cagr=oos_cagr,
            oos_max_dd=oos_metrics.get("max_dd", nan),
            oos_volatility=oos_metrics.get("volatility", nan),
            oos_n_trades=oos_metrics.get("n_trades", 0),
            oos_win_rate=oos_metrics.get("win_rate", nan),
            oos_profit_factor=oos_metrics.get("profit_factor", nan),
            oos_avg_holding_days=oos_metrics.get("avg_holding_days", nan),
            oos_turnover_ann=oos_metrics.get("turnover_ann", nan),
            # OOS time series
            oos_returns=oos_returns,
            oos_nav=oos_nav,
            # Diagnostics
            overfit_ratio=or_val,
            efficiency=eff,
            sanity_warnings=warnings,
            fingerprint=fp,
            fold_status="failed" if fold_failed else "ok",
            _replay=opt_meta.get("_replay"),
            best_params=best_params,
            optimizer_n_evals=optimizer_n_evals,
            optimizer_best_objective=optimizer_best_objective,
            optimizer_trial_values=optimizer_trial_values,
            rank_stability_candidate_oos=rank_stability_candidate_oos,
            rank_stability_selected_logit=rank_stability_selected_logit,
        )

    # ── Private helpers ───────────────────────────────────────────────

    def _failed_result(self, reason: str) -> FoldResult:
        """All-NaN FoldResult with fold_status='failed' — never silent zeros."""
        nan = float("nan")
        empty = pd.Series(dtype=float)
        return FoldResult(
            fold=self._fold,
            is_sharpe=nan,
            is_cagr=nan,
            is_max_dd=nan,
            is_volatility=nan,
            is_n_trades=0,
            is_win_rate=nan,
            is_profit_factor=nan,
            is_avg_holding_days=nan,
            is_turnover_ann=nan,
            oos_sharpe=nan,
            oos_cagr=nan,
            oos_max_dd=nan,
            oos_volatility=nan,
            oos_n_trades=0,
            oos_win_rate=nan,
            oos_profit_factor=nan,
            oos_avg_holding_days=nan,
            oos_turnover_ann=nan,
            oos_returns=empty,
            oos_nav=empty,
            overfit_ratio=nan,
            efficiency=nan,
            sanity_warnings=[f"Fold {self._fold.fold_id}: FAILED — {reason}"],
            fingerprint=self._compute_fold_fingerprint({}, {}),
            fold_status="failed",
        )

    def _get_returns_for_window(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
        *,
        portfolio_data: Any = None,
    ) -> pd.Series:
        """Extract daily returns for a date window."""
        pdata = portfolio_data if portfolio_data is not None else self._portfolio_data
        nav = pdata.net_asset_value
        # Only the first NAV has no predecessor. Internal gaps invalidate the window.
        returns = nav.pct_change(fill_method=None).iloc[1:]
        window_returns = returns.loc[(returns.index >= start) & (returns.index <= end)]
        if not np.isfinite(window_returns.to_numpy(dtype=float, na_value=np.nan)).all():
            return pd.Series(dtype=float)
        if not window_returns.empty:
            window_returns.attrs["base"] = nav.index[nav.index.get_loc(window_returns.index[0]) - 1]
        return window_returns

    def _compute_metrics_for_window(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
        *,
        portfolio_data: Any = None,
    ) -> dict[str, float]:
        """
        Compute key metrics for a date window using PortfolioCalculations.

        Uses lightweight direct computation rather than the full report pipeline.
        """
        pdata = portfolio_data if portfolio_data is not None else self._portfolio_data
        returns = self._get_returns_for_window(start, end, portfolio_data=portfolio_data)

        if returns.empty or len(returns) < 2:
            # An incomplete history cannot supply a valid score.
            nan = float("nan")
            return {
                "sharpe": nan,
                "cagr": nan,
                "max_dd": nan,
                "volatility": nan,
                "n_trades": 0,
                "win_rate": nan,
                "profit_factor": nan,
                "avg_holding_days": nan,
                "turnover_ann": nan,
            }

        n_days = len(returns)
        periods_per_year = max(
            int(
                getattr(
                    pdata,
                    "periods_per_year",
                    infer_periods_per_year(pdata.net_asset_value.index),
                )
            ),
            1,
        )
        years = n_days / periods_per_year
        sessions = pdata.net_asset_value.index
        first = sessions.get_loc(returns.index[0])
        base = sessions[first - 1]
        returns.attrs["base"] = base
        calendar_years = (returns.index[-1] - base).total_seconds() / (86400 * 365.25)

        # CAGR
        total_return = (1.0 + returns).prod() - 1.0
        cagr = (
            (1.0 + total_return) ** (1.0 / calendar_years) - 1.0
            if pd.DatetimeIndex(returns.index).normalize().nunique() >= 20 and calendar_years > 0
            else float("nan")
        )

        # Volatility
        vol = returns.std() * np.sqrt(periods_per_year)

        # Sharpe
        from backtester.portfolio.calc.risk import sample_sharpe

        sharpe = sample_sharpe(
            returns.to_numpy(dtype=float), self._risk_free_rate / periods_per_year, periods_per_year
        )

        # Max drawdown
        nav = (1.0 + returns).cumprod()
        running_max = nav.cummax().clip(lower=1.0)
        dd = (nav - running_max) / running_max
        max_dd = float(dd.min())

        # Trade analytics (if blotter available). Defaults are NaN, not
        # 0.0 — a missing blotter must render "n/a", never a fake zero.
        # avg_holding_days is not computed on this lightweight path at
        # all, so it is always NaN (was: hardcoded 0.0).
        nan = float("nan")
        n_trades = 0
        win_rate = nan
        profit_factor = nan
        avg_holding_days = nan
        turnover_ann = nan

        if self._blotter is not None:
            try:
                trades_df = self._blotter.get_trades_dataframe()
                if trades_df is not None and not trades_df.empty:
                    # Filter trades within window
                    timestamp_col = next(
                        (c for c in ("Timestamp", "timestamp") if c in trades_df.columns),
                        None,
                    )
                    if timestamp_col is not None:
                        ts_col = pd.to_datetime(trades_df[timestamp_col], utc=True)
                        start_utc = pd.Timestamp(start)
                        end_utc = pd.Timestamp(end)
                        start_utc = (
                            start_utc.tz_localize("UTC")
                            if start_utc.tzinfo is None
                            else start_utc.tz_convert("UTC")
                        )
                        end_utc = (
                            end_utc.tz_localize("UTC")
                            if end_utc.tzinfo is None
                            else end_utc.tz_convert("UTC")
                        )
                        mask = (ts_col >= start_utc) & (ts_col <= end_utc)
                        window_trades = trades_df[mask]
                        n_trades = len(window_trades)
                        turnover_ann = 0.0  # no trades → genuinely zero turnover

                        if n_trades > 0:
                            # Win rate from positive PnL trades
                            pnl_col = next(
                                (c for c in ("PnL", "pnl") if c in window_trades.columns),
                                None,
                            )
                            if pnl_col is not None:
                                wins = (window_trades[pnl_col] > 0).sum()
                                win_rate = wins / n_trades if n_trades > 0 else 0.0

                                gross_profit = window_trades.loc[
                                    window_trades[pnl_col] > 0, pnl_col
                                ].sum()
                                gross_loss = abs(
                                    window_trades.loc[window_trades[pnl_col] < 0, pnl_col].sum()
                                )
                                profit_factor = (
                                    gross_profit / gross_loss if gross_loss > 0 else float("inf")
                                )

                            # Annualized dollar turnover — unified with the
                            # reproducibility.py definition:
                            #   (total notional traded / 2) / avg NAV, annualized.
                            # 1.0 = the whole portfolio replaced once per year.
                            notional_col = next(
                                (
                                    c
                                    for c in ("TradeValue", "dollar_amount", "trade_value")
                                    if c in window_trades.columns
                                ),
                                None,
                            )
                            if notional_col is not None:
                                total_notional = window_trades[notional_col].abs().sum()
                                nav_series = pdata.net_asset_value
                                nav_window = nav_series.loc[
                                    (nav_series.index >= start) & (nav_series.index <= end)
                                ]
                                avg_nav = float(nav_window.mean()) if len(nav_window) else nan
                                turnover_ann = (
                                    (total_notional / 2.0) / avg_nav / max(years, 1e-9)
                                    if avg_nav and avg_nav > 0
                                    else nan
                                )

            except Exception as exc:
                # Blotter incompatible with this lightweight path: report
                # NaN (rendered n/a), never a plausible-looking zero.
                logger.warning(
                    f"[WalkForward] Fold {self._fold.fold_id}: trade analytics "
                    f"failed ({exc}); trade metrics set to NaN"
                )
                n_trades = 0
                win_rate = nan
                profit_factor = nan
                avg_holding_days = nan
                turnover_ann = nan

        return {
            "sharpe": float(sharpe),
            "cagr": float(cagr),
            "max_dd": max_dd,
            "volatility": float(vol),
            "n_trades": n_trades,
            "win_rate": float(win_rate),
            "profit_factor": float(profit_factor),
            "avg_holding_days": float(avg_holding_days),
            "turnover_ann": float(turnover_ann),
        }

    def _optimizer_rate(self) -> dict[str, Any]:
        params = inspect.signature(self._optimizer.optimize).parameters
        kwargs: dict[str, Any] = {}
        if "risk_free_rate" in params:
            kwargs["risk_free_rate"] = self._risk_free_rate
        if "expected_sessions" in params:
            kwargs["expected_sessions"] = self._portfolio_data.net_asset_value.index
        return kwargs

    def _replay_inputs(self, bt: Any) -> dict[str, Any] | None:
        """Capture post-limit daily close targets. Never infer holdings from a NAV."""
        from backtester.core import Backtester
        from backtester.execution.contract_spec import ContractSpec
        from backtester.portfolio.rebalance import RebalancePolicy
        from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

        if (
            not isinstance(bt, Backtester)
            or bt.instruments_data is None
            or bt.execution_mode != "weights"
            or bt.weight_execution != "fast"
            or bt._granularity != "1d"
            or bt._rebalance_policy.calendar_dates is not None
            or bt._rebalance_policy != RebalancePolicy()
            or bt.base_currency != "USD"
            or bt.cash_yield_annual
            or type(bt.weight_cost_model) is not FixedBpsWeightCostModel
            or bt.financing is not None
            or bt.equity_events is not None
        ):
            return None
        account = bt.portfolio_data
        if account is None or account.weights is None or account.stale_mark_exposure.get("blocked"):
            return None
        nav = account.net_asset_value
        dates = nav.index[(nav.index >= self._fold.oos_start) & (nav.index <= self._fold.oos_end)]
        if (
            len(dates) == 0
            or account.rebalance_flags is None
            or not account.rebalance_flags.reindex(dates, fill_value=False).fillna(False).all()
        ):
            return None
        previous = nav.index[nav.index < dates[0]]
        if previous.empty:
            return None
        weights = account.weights.loc[dates]
        if (
            weights.lt(-1e-12).any().any()
            or weights.sum(axis=1).gt(1 + 1e-10).any()
            or not np.isfinite(weights).all().all()
            or any(bt._contract_spec(s) != ContractSpec.equity(s) for s in weights.columns)
        ):
            return None
        prices = bt.instruments_data.get_feature("adj_close").loc[
            previous[-1] : dates[-1], weights.columns
        ]
        if not np.isfinite(prices).all().all() or prices.le(0).any().any():
            return None
        return dict(
            symbols=list(weights.columns),
            price_basis=bt.price_basis,
            bps=bt.weight_cost_model.total_bps,
            minimum=bt.weight_cost_model.min_trade_value,
            base=previous[-1].isoformat(),
            prices=prices.to_numpy().tolist(),
            weights=weights.to_numpy().tolist(),
        )

    def _run_fold_refit(self) -> tuple[Any, dict[str, Any]]:
        opt_meta: dict[str, Any] = {}
        best_params: dict[str, Any] = {}

        if self._optimizer is not None:
            opt_result = self._run_async(
                self._optimizer.optimize(
                    self._backtester_factory,
                    self._fold.train_start.strftime("%Y-%m-%d"),
                    self._fold.effective_is_end.strftime("%Y-%m-%d"),
                    self._base_config,
                    **self._optimizer_rate(),
                )
            )
            best_params = dict(getattr(opt_result, "best_params", {}) or {})
            opt_meta = self._optimizer_meta(opt_result, best_params)

            # Opt-in rolling rank stability: evaluate top-K IS trials OOS.
            if self._rank_stability_trials >= 2:
                candidate_oos, lam = self._evaluate_rank_stability_candidates(opt_result)
                opt_meta["rank_stability_candidate_oos"] = candidate_oos
                opt_meta["rank_stability_selected_logit"] = lam

        bt = self._build_fold_backtester(best_params)
        self._run_backtester(bt)
        self._blotter = getattr(bt, "blotter", None)
        pdata = getattr(bt, "portfolio_data", None)
        if pdata is None:
            raise ValueError("backtester_factory result must expose portfolio_data after run")
        self._validate_fold_portfolio_bounds(pdata)
        if not opt_meta.get("optimizer_all_failed"):
            opt_meta["_replay"] = self._replay_inputs(bt)
        return pdata, opt_meta

    async def _run_fold_refit_async(self) -> tuple[Any, dict[str, Any]]:
        opt_meta: dict[str, Any] = {}
        best_params: dict[str, Any] = {}

        if self._optimizer is not None:
            opt_result_or_awaitable = self._optimizer.optimize(
                self._backtester_factory,
                self._fold.train_start.strftime("%Y-%m-%d"),
                self._fold.effective_is_end.strftime("%Y-%m-%d"),
                self._base_config,
                **self._optimizer_rate(),
            )
            if inspect.isawaitable(opt_result_or_awaitable):
                opt_result = await opt_result_or_awaitable
            else:
                opt_result = opt_result_or_awaitable
            best_params = dict(getattr(opt_result, "best_params", {}) or {})
            opt_meta = self._optimizer_meta(opt_result, best_params)

            if self._rank_stability_trials >= 2:
                candidate_oos, lam = await self._evaluate_rank_stability_candidates_async(
                    opt_result
                )
                opt_meta["rank_stability_candidate_oos"] = candidate_oos
                opt_meta["rank_stability_selected_logit"] = lam

        bt = self._build_fold_backtester(best_params)
        await self._run_backtester_async(bt)
        self._blotter = getattr(bt, "blotter", None)
        pdata = getattr(bt, "portfolio_data", None)
        if pdata is None:
            raise ValueError("backtester_factory result must expose portfolio_data after run")
        self._validate_fold_portfolio_bounds(pdata)
        if not opt_meta.get("optimizer_all_failed"):
            opt_meta["_replay"] = self._replay_inputs(bt)
        return pdata, opt_meta

    @staticmethod
    def _optimizer_meta(opt_result: Any, best_params: dict[str, Any]) -> dict[str, Any]:
        """Extract fold-level optimizer metadata from an OptimizationResult."""
        return {
            "best_params": best_params or None,
            "optimizer_n_evals": getattr(opt_result, "n_evaluated", None),
            "optimizer_best_objective": getattr(opt_result, "best_objective", None),
            "optimizer_trial_values": FoldRunner._extract_trial_values(opt_result),
            "optimizer_all_failed": bool(getattr(opt_result, "all_trials_failed", False)),
        }

    @staticmethod
    def _extract_trial_values(opt_result: Any) -> list[float] | None:
        """Completed-trial objective values — the DSR trial population."""
        trials = getattr(opt_result, "trials", None) or []
        vals = [
            float(t.value)
            for t in trials
            if getattr(t, "state", "COMPLETE") == "COMPLETE"
            and np.isfinite(getattr(t, "value", np.nan))
        ]
        if vals:
            return vals
        # Fallback for optimizers that only populate all_results
        df = getattr(opt_result, "all_results", None)
        if df is not None and "objective" in getattr(df, "columns", []):
            arr = pd.to_numeric(df["objective"], errors="coerce").to_numpy(dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size:
                return [float(v) for v in arr]
        return None

    # ── Rolling top-K OOS rank-stability evaluation (opt-in) ─────────

    def _rank_stability_top_trials(self, opt_result: Any) -> list[Any]:
        top_k = getattr(opt_result, "top_k", None)
        if top_k is None:
            return []
        top = top_k(self._rank_stability_trials)
        return top if len(top) >= 2 else []

    def _rank_stability_logit_from_scores(self, oos_scores: list[float]) -> float | None:
        """λ of the IS-selected trial (top_k[0]) among candidate OOS scores."""
        if not oos_scores:
            return None
        # A failed trial ranks below every finite candidate. All failures tie.
        ranks = (
            pd.Series(oos_scores, dtype=float)
            .replace([np.inf, -np.inf], np.nan)
            .rank(na_option="bottom", ascending=False)
        )
        scores = (-ranks).tolist()
        return selected_trial_rank_logit(scores[0], scores)

    def _oos_score_for_params(self, pdata: Any) -> float:
        """OOS Sharpe of a candidate backtest (higher = better rank)."""
        metrics = self._compute_metrics_for_window(
            self._fold.oos_start, self._fold.oos_end, portfolio_data=pdata
        )
        return float(metrics["sharpe"])

    def _evaluate_rank_stability_candidates(
        self, opt_result: Any
    ) -> tuple[list[float] | None, float | None]:
        """
        Re-backtest the optimizer's top-K IS trials over the fold window
        and score each on the OOS slice (by OOS Sharpe; the ranking
        assumes higher-is-better regardless of the IS objective
        direction).  Failed candidates score -inf (worst rank).
        """
        top = self._rank_stability_top_trials(opt_result)
        if not top:
            return None, None

        oos_scores: list[float] = []
        for tr in top:
            try:
                bt = self._build_fold_backtester(dict(tr.params))
                self._run_backtester(bt)
                pdata = getattr(bt, "portfolio_data", None)
                if pdata is None:
                    raise ValueError("candidate backtester exposes no portfolio_data")
                self._validate_fold_portfolio_bounds(pdata)
                oos_scores.append(self._oos_score_for_params(pdata))
            except Exception as credential_error:
                MissingCredentialsError.reraise_if_required(credential_error)
                oos_scores.append(float("-inf"))
        return oos_scores, self._rank_stability_logit_from_scores(oos_scores)

    async def _evaluate_rank_stability_candidates_async(
        self, opt_result: Any
    ) -> tuple[list[float] | None, float | None]:
        """Async twin of ``_evaluate_rank_stability_candidates``."""
        top = self._rank_stability_top_trials(opt_result)
        if not top:
            return None, None

        oos_scores: list[float] = []
        for tr in top:
            try:
                bt = self._build_fold_backtester(dict(tr.params))
                await self._run_backtester_async(bt)
                pdata = getattr(bt, "portfolio_data", None)
                if pdata is None:
                    raise ValueError("candidate backtester exposes no portfolio_data")
                self._validate_fold_portfolio_bounds(pdata)
                oos_scores.append(self._oos_score_for_params(pdata))
            except Exception as credential_error:
                MissingCredentialsError.reraise_if_required(credential_error)
                oos_scores.append(float("-inf"))
        return oos_scores, self._rank_stability_logit_from_scores(oos_scores)

    def _build_fold_backtester(self, best_params: dict[str, Any]) -> Any:
        """
        Instantiate the per-fold backtester over [train_start, oos_end].

        LEAKAGE WARNING for strategy authors: the fold backtester runs
        over the FULL fold window (IS + OOS). Any strategy that computes
        full-window statistics — z-score/min-max normalization, whole-
        sample means or volatilities, fitted scalers — leaks OOS data
        into the IS fit even under per-fold refit. Signal features must
        use rolling or train-only (expanding, anchored at train_start)
        statistics for the OOS metrics to be honest.
        """
        assert self._backtester_factory is not None
        train_start = self._fold.train_start.strftime("%Y-%m-%d")
        train_end = self._fold.effective_is_end.strftime("%Y-%m-%d")
        oos_start = self._fold.oos_start.strftime("%Y-%m-%d")
        oos_end = self._fold.oos_end.strftime("%Y-%m-%d")
        from backtester.walkforward.optimization.grid import _window_inputs

        bounded = _window_inputs(self._base_config, train_start, oos_end)
        selected = _window_inputs(best_params, train_start, oos_end)
        config = {
            **bounded,
            **selected,
            "backtest_period": {"start": train_start, "end": oos_end},
        }
        try:
            return self._backtester_factory(
                fold=self._fold,
                train_start=train_start,
                train_end=train_end,
                oos_start=oos_start,
                oos_end=oos_end,
                params=selected,
                base_config=bounded,
            )
        except TypeError:
            return self._backtester_factory(**config)

    def _validate_fold_portfolio_bounds(self, portfolio_data: Any) -> None:
        """Fail closed when a custom factory ignores the requested fold dates."""
        if getattr(portfolio_data, "stale_mark_exposure", {}).get("blocked"):
            raise ValueError("Unverified valuation cannot enter fold rankings")
        nav = getattr(portfolio_data, "net_asset_value", None)
        if nav is None or not hasattr(nav, "index") or len(nav.index) == 0:
            raise ValueError(
                "per-fold refit produced no dated net_asset_value; fold bounds cannot be audited"
            )

        index = pd.DatetimeIndex(nav.index)
        if index.hasnans:
            raise ValueError(
                "per-fold refit produced NaT timestamps; fold bounds cannot be audited"
            )
        if index.tz is not None:
            index = index.tz_convert("UTC").tz_localize(None)
        actual_start = pd.Timestamp(index.min()).normalize()
        actual_end = pd.Timestamp(index.max()).normalize()

        requested_start = pd.Timestamp(self._fold.train_start)
        requested_end = pd.Timestamp(self._fold.oos_end)
        if requested_start.tzinfo is not None:
            requested_start = requested_start.tz_convert("UTC").tz_localize(None)
        if requested_end.tzinfo is not None:
            requested_end = requested_end.tz_convert("UTC").tz_localize(None)
        requested_start = requested_start.normalize()
        requested_end = requested_end.normalize()

        if actual_start < requested_start or actual_end > requested_end:
            raise ValueError(
                "per-fold refit escaped requested date bounds: "
                f"requested [{requested_start.date()}, {requested_end.date()}], "
                f"produced [{actual_start.date()}, {actual_end.date()}]. "
                "Propagate the factory train_start/oos_end strings into "
                "backtest_period."
            )

        from .optimization.grid import _validate_sessions

        _validate_sessions(
            nav,
            str(requested_start),
            str(requested_end),
            self._portfolio_data.net_asset_value.index,
        )

    def _run_backtester(self, bt: Any) -> None:
        runner = getattr(bt, "run_strategy", None) or getattr(bt, "run", None)
        if runner is None:
            raise ValueError("backtester_factory result must provide run_strategy() or run()")
        result = runner()
        if inspect.isawaitable(result):
            self._run_async(result)

    async def _run_backtester_async(self, bt: Any) -> None:
        runner = getattr(bt, "run_strategy", None) or getattr(bt, "run", None)
        if runner is None:
            raise ValueError("backtester_factory result must provide run_strategy() or run()")
        result = runner()
        if inspect.isawaitable(result):
            await result

    @staticmethod
    def _run_async(awaitable: Any) -> Any:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(awaitable)
        close = getattr(awaitable, "close", None)
        if callable(close):
            close()
        raise RuntimeError("WalkForward per-fold refit cannot run inside an active event loop")

    def _compute_fold_fingerprint(self, is_metrics: dict, oos_metrics: dict) -> str:
        """Deterministic hash for this fold's config + results."""
        payload = json.dumps(
            {
                "fold_id": self._fold.fold_id,
                "scheme": self._fold.scheme,
                "train_start": str(self._fold.train_start),
                "train_end": str(self._fold.train_end),
                "oos_start": str(self._fold.oos_start),
                "oos_end": str(self._fold.oos_end),
                "is_sharpe": is_metrics.get("sharpe"),
                "oos_sharpe": oos_metrics.get("sharpe"),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]
