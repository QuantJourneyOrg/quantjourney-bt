"""
WalkForwardEngine — orchestrator for walk-forward validation.

Responsibilities (and only these):
    1. Generate folds via the appropriate FoldScheme.
    2. Dispatch FoldRunner for each fold (sequential or parallel).
    3. Aggregate OOS results via statistics subpackage.
    4. Build and return WalkForwardResult.

All computation is delegated — the engine is a thin loop.

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from backtester.portfolio.config import resolve_risk_free_rate
from backtester.reporting_frequency import infer_periods_per_year
from backtester.utils.logger import logger
from backtester.walkforward.config import WalkForwardConfig
from backtester.walkforward.folds import fold_scheme_factory
from backtester.walkforward.persistence import _identity, load_checkpoint, save_checkpoint
from backtester.walkforward.result import FoldResult, WalkForwardResult
from backtester.walkforward.runner import FoldRunner
from backtester.walkforward.statistics.aggregation import (
    aggregate_oos_returns,
    bootstrap_sharpe_ci,
    compute_composite_metrics,
)
from backtester.walkforward.statistics.deflated_sharpe import deflated_sharpe
from backtester.walkforward.statistics.overfit import (
    aggregate_efficiency,
    aggregate_overfit_ratio,
    sharpe_decay,
)
from backtester.walkforward.statistics.pbo import (
    walk_forward_top_k_rank_failure_rate,
)


class WalkForwardEngine:
    """
    Orchestrates multi-fold walk-forward validation.

    Usage::

        from backtester.walkforward import WalkForwardEngine, WalkForwardConfig

        config = WalkForwardConfig(scheme="rolling", train_months=24, test_months=6)
        engine = WalkForwardEngine(config=config)
        result = engine.run(portfolio_data=pd_data)
        print(result.summary())
    """

    def __init__(
        self,
        config: WalkForwardConfig,
        *,
        blotter: Any = None,
        initial_capital: float = 100_000.0,
        risk_free_rate: float | None = None,
        checkpoint_dir: str | None = None,
        backtester_factory: Callable[..., Any] | None = None,
        optimizer: Any = None,
        base_config: dict[str, Any] | None = None,
    ) -> None:
        self._config = config
        self._blotter = blotter
        self._initial_capital = initial_capital
        self._configured_rate = risk_free_rate
        self._risk_free_rate = resolve_risk_free_rate(risk_free_rate)
        self._checkpoint_dir = checkpoint_dir
        self._backtester_factory = backtester_factory
        self._optimizer = optimizer
        self._base_config = dict(base_config or {})
        self._periods_per_year = 252

    @property
    def mode(self) -> str:
        return "per_fold_refit" if self._backtester_factory is not None else "slice_diagnostics"

    def run(
        self,
        portfolio_data: Any,  # PortfolioData
        *,
        resume: bool = False,
    ) -> WalkForwardResult:
        """
        Execute walk-forward validation.

        Args:
            portfolio_data: Full-period PortfolioData.
            resume: If True and checkpoint_dir is set, resume from last checkpoint.

        Returns:
            WalkForwardResult with per-fold and aggregate metrics.
        """
        # 1. Extract trading dates from NAV index
        self._risk_free_rate = resolve_risk_free_rate(
            self._configured_rate,
            self._base_config.get(
                "risk_free_rate", getattr(portfolio_data, "risk_free_rate", None)
            ),
        )
        trading_dates = portfolio_data.net_asset_value.index.sort_values()
        if len(trading_dates) < 2:
            raise ValueError("Insufficient data for walk-forward (need >= 2 trading days)")
        self._periods_per_year = max(
            int(
                getattr(
                    portfolio_data,
                    "periods_per_year",
                    infer_periods_per_year(trading_dates),
                )
            ),
            1,
        )

        start = trading_dates[0]
        end = trading_dates[-1]

        if self._config.verbose:
            logger.info(
                f"[WalkForward] Starting {self._config.scheme} WF: "
                f"{start.date()} → {end.date()}, "
                f"mode={self.mode}, "
                f"train={self._config.train_months}m, test={self._config.test_months}m, "
                f"purge={self._config.purge_days}d, "
                "extra_pre_oos_purge="
                f"{self._config.resolved_extra_pre_oos_purge_pct:.0%}"
            )

        # 2. Generate folds
        scheme = fold_scheme_factory(self._config)
        folds = scheme.generate_folds(start, end, trading_dates)

        if not folds:
            raise ValueError(
                f"No valid folds generated for {self._config.scheme} scheme "
                f"with train={self._config.train_months}m, test={self._config.test_months}m "
                f"over {start.date()} → {end.date()}"
            )

        if self._config.verbose:
            logger.info(f"[WalkForward] Generated {len(folds)} folds")

        # 3. Resume from checkpoint if requested
        completed_results: dict[int, FoldResult] = {}
        if resume and not self._checkpoint_dir:
            raise ValueError("Specify a checkpoint directory to resume")
        identity = _identity(self, portfolio_data) if self._checkpoint_dir else None
        if resume and self._checkpoint_dir:
            completed_results = load_checkpoint(
                self._checkpoint_dir, identity=identity, folds=folds
            )
            if completed_results and self._config.verbose:
                logger.info(f"[WalkForward] Resumed {len(completed_results)} folds from checkpoint")

        # 4. Execute folds
        fold_results: list[FoldResult] = []

        for fold in folds:
            # Skip already-completed folds
            if fold.fold_id in completed_results:
                fold_results.append(completed_results[fold.fold_id])
                continue

            if self._config.verbose:
                logger.info(
                    f"[WalkForward] Fold {fold.fold_id}: "
                    f"IS {fold.train_start.date()} → {fold.effective_is_end.date()}, "
                    f"OOS {fold.oos_start.date()} → {fold.oos_end.date()}"
                )

            runner = FoldRunner(
                fold=fold,
                portfolio_data=portfolio_data,
                blotter=self._blotter,
                initial_capital=self._initial_capital,
                risk_free_rate=self._risk_free_rate,
                backtester_factory=self._backtester_factory,
                optimizer=self._optimizer,
                base_config=self._base_config,
                rank_stability_trials=self._config.resolved_rank_stability_trials,
            )
            result = runner.run()
            fold_results.append(result)

            # Checkpoint
            if self._checkpoint_dir:
                completed_results[fold.fold_id] = result
                save_checkpoint(self._checkpoint_dir, completed_results, identity=identity)

        # 5. Aggregate
        wf_result = self._aggregate(fold_results)

        if self._config.verbose:
            dsr_label = (
                "pooled-OOS-vs-IS-hurdle"
                if wf_result.deflated_sharpe_method == "pooled_walk_forward_dsr_style"
                else "PSR-N1"
            )
            dsr_str = (
                f", {dsr_label}={wf_result.deflated_sharpe:.2f}"
                if wf_result.deflated_sharpe is not None
                else ""
            )
            rank_failure = wf_result.walk_forward_top_k_rank_failure_rate
            rank_str = f", WF-rank-failure={rank_failure:.2f}" if rank_failure is not None else ""
            logger.info(
                f"[WalkForward] Complete: OOS Sharpe={wf_result.oos_sharpe:.2f}, "
                f"Overfit Ratio={wf_result.overfit_ratio:.2f}, "
                f"Efficiency={wf_result.efficiency:.2f}"
                f"{dsr_str}{rank_str}"
            )

        return wf_result

    async def run_async(
        self,
        portfolio_data: Any,  # PortfolioData
        *,
        resume: bool = False,
    ) -> WalkForwardResult:
        """
        Execute walk-forward validation from an active event loop.

        This is equivalent to ``run()`` but awaits per-fold backtester refits when
        ``backtester_factory`` returns an async strategy.
        """
        self._risk_free_rate = resolve_risk_free_rate(
            self._configured_rate,
            self._base_config.get(
                "risk_free_rate", getattr(portfolio_data, "risk_free_rate", None)
            ),
        )
        trading_dates = portfolio_data.net_asset_value.index.sort_values()
        if len(trading_dates) < 2:
            raise ValueError("Insufficient data for walk-forward (need >= 2 trading days)")
        self._periods_per_year = max(
            int(
                getattr(
                    portfolio_data,
                    "periods_per_year",
                    infer_periods_per_year(trading_dates),
                )
            ),
            1,
        )

        start = trading_dates[0]
        end = trading_dates[-1]

        if self._config.verbose:
            logger.info(
                f"[WalkForward] Starting {self._config.scheme} WF: "
                f"{start.date()} → {end.date()}, "
                f"mode={self.mode}, "
                f"train={self._config.train_months}m, test={self._config.test_months}m, "
                f"purge={self._config.purge_days}d, "
                "extra_pre_oos_purge="
                f"{self._config.resolved_extra_pre_oos_purge_pct:.0%}"
            )

        scheme = fold_scheme_factory(self._config)
        folds = scheme.generate_folds(start, end, trading_dates)

        if not folds:
            raise ValueError(
                f"No valid folds generated for {self._config.scheme} scheme "
                f"with train={self._config.train_months}m, test={self._config.test_months}m "
                f"over {start.date()} → {end.date()}"
            )

        if self._config.verbose:
            logger.info(f"[WalkForward] Generated {len(folds)} folds")

        completed_results: dict[int, FoldResult] = {}
        if resume and not self._checkpoint_dir:
            raise ValueError("Specify a checkpoint directory to resume")
        identity = _identity(self, portfolio_data) if self._checkpoint_dir else None
        if resume and self._checkpoint_dir:
            completed_results = load_checkpoint(
                self._checkpoint_dir, identity=identity, folds=folds
            )
            if completed_results and self._config.verbose:
                logger.info(f"[WalkForward] Resumed {len(completed_results)} folds from checkpoint")

        fold_results: list[FoldResult] = []

        for fold in folds:
            if fold.fold_id in completed_results:
                fold_results.append(completed_results[fold.fold_id])
                continue

            if self._config.verbose:
                logger.info(
                    f"[WalkForward] Fold {fold.fold_id}: "
                    f"IS {fold.train_start.date()} → {fold.effective_is_end.date()}, "
                    f"OOS {fold.oos_start.date()} → {fold.oos_end.date()}"
                )

            runner = FoldRunner(
                fold=fold,
                portfolio_data=portfolio_data,
                blotter=self._blotter,
                initial_capital=self._initial_capital,
                risk_free_rate=self._risk_free_rate,
                backtester_factory=self._backtester_factory,
                optimizer=self._optimizer,
                base_config=self._base_config,
                rank_stability_trials=self._config.resolved_rank_stability_trials,
            )
            result = await runner.run_async()
            fold_results.append(result)

            if self._checkpoint_dir:
                completed_results[fold.fold_id] = result
                save_checkpoint(self._checkpoint_dir, completed_results, identity=identity)

        wf_result = self._aggregate(fold_results)

        if self._config.verbose:
            dsr_label = (
                "pooled-OOS-vs-IS-hurdle"
                if wf_result.deflated_sharpe_method == "pooled_walk_forward_dsr_style"
                else "PSR-N1"
            )
            dsr_str = (
                f", {dsr_label}={wf_result.deflated_sharpe:.2f}"
                if wf_result.deflated_sharpe is not None
                else ""
            )
            rank_failure = wf_result.walk_forward_top_k_rank_failure_rate
            rank_str = f", WF-rank-failure={rank_failure:.2f}" if rank_failure is not None else ""
            logger.info(
                f"[WalkForward] Complete: OOS Sharpe={wf_result.oos_sharpe:.2f}, "
                f"Overfit Ratio={wf_result.overfit_ratio:.2f}, "
                f"Efficiency={wf_result.efficiency:.2f}"
                f"{dsr_str}{rank_str}"
            )

        return wf_result

    # ── Aggregation ───────────────────────────────────────────────────

    def _continuous_account(
        self, folds: list[FoldResult]
    ) -> tuple[pd.Series, pd.Series, dict[str, Any]] | None:
        """Trade one daily equity book from cash to cash, including each switch."""
        from backtester.execution.contract_spec import ContractSpec
        from backtester.portfolio.accounting.ledger import build_weight_ledger
        from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

        if not folds or self.mode != "per_fold_refit":
            return None
        first = folds[0]._replay
        if not first:
            return None
        columns = first["symbols"]
        previous = pd.Timestamp(first["base"])
        seed = previous
        prior = first["prices"][0]
        prices = [pd.DataFrame([prior], index=[seed], columns=columns)]
        targets = [pd.DataFrame(0.0, index=[seed], columns=columns)]
        for fold in folds:
            part = fold._replay
            dates = fold.oos_returns.index
            if (
                not part
                or dates.empty
                or pd.Timestamp(part["base"]) != previous
                or part["prices"][0] != prior
                or dates[0] <= previous
                or any(part[k] != first[k] for k in ("symbols", "price_basis", "bps", "minimum"))
            ):
                return None
            previous = dates[-1]
            prior = part["prices"][-1]
            prices.append(pd.DataFrame(part["prices"][1:], index=dates, columns=columns))
            targets.append(pd.DataFrame(part["weights"], index=dates, columns=columns))
        px = pd.concat(prices, verify_integrity=True)
        weights = pd.concat(targets, verify_integrity=True)
        # The final close liquidates the carried holdings after that day's return.
        weights.iloc[-1] = 0.0
        gross = (weights.shift(1) * px.pct_change(fill_method=None)).sum(axis=1)
        flags = pd.Series(True, index=px.index)
        flags.iloc[0] = False
        account, details, _ = build_weight_ledger(
            actual_weights=weights,
            prices=px,
            portfolio_returns=gross,
            initial_capital=self._initial_capital,
            rebalance_flags=flags,
            cost_model=FixedBpsWeightCostModel(first["bps"], first["minimum"]),
            contract_spec_resolver=ContractSpec.equity,
        )
        if (
            not account.nav.index.equals(px.index)
            or account.nav.le(0).any()
            or account.cash.lt(-1e-7).any()
            or account.positions.iloc[-1].ne(0).any()
            or abs(account.nav.iloc[-1] - account.cash.iloc[-1]) > 1e-7
        ):
            return None
        r = account.nav.pct_change(fill_method=None).iloc[1:]
        nav = account.nav.iloc[1:] / account.nav.iloc[0]
        for series in (r, nav):
            series.attrs.update(base=seed, oos_aggregation="continuous_account")
        return (
            r,
            nav,
            dict(
                costs=float(details.total_cost.sum()),
                cash=float(account.cash.iloc[-1]),
                sessions=len(r),
                price_basis=first["price_basis"],
                bps=first["bps"],
                transitions=[
                    dict(
                        date=fr.oos_returns.index[0].isoformat(),
                        cost=float(details.total_cost.loc[fr.oos_returns.index[0]]),
                    )
                    for fr in folds
                ],
                liquidation=float(details.total_cost.iloc[-1]),
            ),
        )

    def _aggregate(self, fold_results: list[FoldResult]) -> WalkForwardResult:
        """Build WalkForwardResult from completed fold results."""

        # Collect warnings
        all_warnings: list[str] = []

        # Failed folds (empty NAV window / refit crash) carry NaN metrics
        # and must be excluded from all aggregates — never averaged in.
        ok_folds = [fr for fr in fold_results if fr.fold_status == "ok"]
        failed_folds = [fr for fr in fold_results if fr.fold_status != "ok"]
        if failed_folds:
            failed_ids = ", ".join(str(fr.fold.fold_id) for fr in failed_folds)
            all_warnings.append(
                f"{len(failed_folds)}/{len(fold_results)} folds FAILED "
                f"(ids: {failed_ids}) — excluded from aggregate metrics"
            )
            logger.warning(f"[WalkForward] {all_warnings[-1]}")

        # Concatenate OOS returns
        oos_returns_list = [fr.oos_returns for fr in ok_folds if not fr.oos_returns.empty]
        oos_returns, oos_nav = aggregate_oos_returns(oos_returns_list)
        aggregation = oos_returns.attrs["oos_aggregation"]
        if aggregation == "synthetic_overlap_mean":
            all_warnings.append(
                "Overlapping OOS windows. Synthetic mean on shared dates. No continuous account."
            )

        # Composite metrics from concatenated returns
        proof = (
            self._continuous_account(ok_folds)
            if not failed_folds and aggregation == "concatenated_windows"
            else None
        )
        diagnostic_only = proof is None
        evidence = None
        if proof is not None:
            oos_returns, oos_nav, evidence = proof
            aggregation = "continuous_account"
        if diagnostic_only:
            all_warnings.append(
                "Independent folds are diagnostic only. No verified continuous ledger."
            )
        if oos_returns.empty or diagnostic_only:
            nan = float("nan")
            composite = {"sharpe": nan, "cagr": nan, "max_dd": nan, "volatility": nan}
        else:
            composite = compute_composite_metrics(
                oos_returns,
                risk_free_rate=self._risk_free_rate,
                trading_days=self._periods_per_year,
            )

        # Bootstrap CI for the composite Sharpe (stationary block
        # bootstrap, seeded from config.seed for reproducibility).
        sharpe_ci = None
        if not oos_returns.empty and not diagnostic_only:
            sharpe_ci = bootstrap_sharpe_ci(
                oos_returns,
                seed=self._config.seed,
                risk_free_rate=self._risk_free_rate,
                trading_days=self._periods_per_year,
            )

        # Overfit diagnostics (ok folds only)
        is_sharpes = [fr.is_sharpe for fr in ok_folds]
        oos_sharpes = [fr.oos_sharpe for fr in ok_folds]
        is_cagrs = [fr.is_cagr for fr in ok_folds]
        oos_cagrs = [fr.oos_cagr for fr in ok_folds]

        if ok_folds:
            or_val = aggregate_overfit_ratio(is_sharpes, oos_sharpes)
            eff_val = aggregate_efficiency(is_cagrs, oos_cagrs)
            decay = sharpe_decay(oos_sharpes)
        else:
            or_val = float("nan")
            eff_val = float("nan")
            decay = float("nan")

        # ── Sharpe selection diagnostic ───────────────────────────────
        # Candidate: the aggregated OOS daily return series (T, skew, raw
        # kurtosis, and per-day Sharpe all come from the SAME series).
        # Trial objectives are pooled across chronological training folds.
        # That keeps the implemented calculation internally consistent, but
        # it is an extension rather than canonical DSR for one common trial
        # population. It is therefore labelled ``pooled_walk_forward_dsr_style``.
        # Objective values are annualized Sharpes, so they are de-annualized
        # to the native return cadence. No usable optimizer population means
        # N = 1 and the statistic is labelled as PSR, not DSR. Folds themselves
        # are never counted as trials.
        #
        # Mode caveats:
        # - slice_diagnostics: the "OOS" series is an in-sample slice of
        #   one full-period run — DSR would bless in-sample performance,
        #   so it is reported as unavailable (None) with a reason.
        # - per_fold_refit: the concatenated OOS series spans folds with
        #   potentially DIFFERENT best_params. The DSR then measures the
        #   whole tune-then-trade process, not one fixed parameterization.
        dsr_val = None
        dsr_reason = None
        dsr_method = None
        dsr_raw_completed_trials = None
        dsr_effective_trials = None
        if diagnostic_only:
            dsr_reason = "No continuous out-of-sample account"
        elif self.mode == "slice_diagnostics":
            dsr_reason = "in-sample; DSR not meaningful without independent trials"
        elif self._config.compute_deflated_sharpe and len(oos_returns) >= 3:
            ret_std = float(oos_returns.std(ddof=1))
            if len(oos_returns) >= 4 and ret_std > 0.0 and np.isfinite(composite["sharpe"]):
                ann = math.sqrt(float(self._periods_per_year))
                rfr_daily = self._risk_free_rate / float(self._periods_per_year)
                sr_daily = (float(oos_returns.mean()) - rfr_daily) / ret_std
                skew = float(oos_returns.skew())
                kurt_raw = float(oos_returns.kurt()) + 3.0  # pandas kurt() is excess

                pooled_trials = [
                    v / ann
                    for fr in ok_folds
                    for v in (fr.optimizer_trial_values or [])
                    if v is not None and np.isfinite(v)
                ]
                optimizer_used = any(
                    fr.optimizer_n_evals for fr in ok_folds if fr.optimizer_n_evals
                )
                if optimizer_used and not pooled_trials:
                    all_warnings.append(
                        "DSR computed without multiple-testing deflation (N=1): "
                        "optimizer was used but per-trial objective values are "
                        "unavailable"
                    )

                dsr_raw_completed_trials = len(pooled_trials) if pooled_trials else 1
                dsr_effective_trials = (
                    self._config.dsr_effective_n_trials
                    if self._config.dsr_effective_n_trials is not None
                    else float(dsr_raw_completed_trials)
                )
                dsr_method = (
                    "pooled_walk_forward_dsr_style"
                    if pooled_trials and optimizer_used
                    else "probabilistic_sharpe_n1"
                )
                dsr_val = deflated_sharpe(
                    pooled_trials,
                    n_trials=dsr_raw_completed_trials,
                    effective_n_trials=dsr_effective_trials,
                    observed_sr=sr_daily,
                    n_obs=len(oos_returns),
                    skewness=skew,
                    kurtosis=kurt_raw,
                )

        # ── Rolling top-K OOS rank-stability diagnostic ───────────────
        # This is a fold-wise rank failure rate, not canonical CSCV PBO.
        # It ranks the IS winner only within the top-K trials selected IS
        # and uses rolling folds rather than symmetric CSCV combinations.
        rank_failure = None
        rank_reason = None
        if self._config.rank_stability_enabled:
            logits = [
                fr.rank_stability_selected_logit
                for fr in ok_folds
                if fr.rank_stability_selected_logit is not None
            ]
            if len(logits) >= 4:
                rank_failure = walk_forward_top_k_rank_failure_rate(logits)
                if math.isnan(rank_failure):
                    rank_failure = None
                    rank_reason = "no finite selection-rank logits across folds"
            elif logits:
                rank_reason = f"only {len(logits)} folds have per-trial OOS ranks (need >= 4)"
            else:
                rank_reason = (
                    "requires per-trial OOS evaluation; set "
                    "WalkForwardConfig.rank_stability_trials=K (>=2) with an optimizer to "
                    "evaluate top-K trials OOS per fold"
                )
            if rank_failure is None and rank_reason:
                all_warnings.append(f"WF top-K rank failure unavailable: {rank_reason}")
        if self._backtester_factory is None:
            all_warnings.append(
                "Walk-forward mode=slice_diagnostics: metrics are computed from "
                "a full-period NAV; pass backtester_factory for per-fold refit."
            )
        for fr in fold_results:
            all_warnings.extend(fr.sanity_warnings)

        # Add aggregate-level warnings
        if decay < -0.05:
            all_warnings.append("Sharpe decay slope is strongly negative — alpha may be decaying")
        elif decay < -0.01:
            all_warnings.append("Sharpe decay slope is negative — mild alpha decay detected")

        if or_val > 2.5:
            all_warnings.append(f"Aggregate overfit ratio {or_val:.1f} > 2.5 — likely overfit")

        finite_oos = [s for s in oos_sharpes if np.isfinite(s)]
        neg_folds = sum(1 for s in finite_oos if s < self._config.min_oos_sharpe)
        if neg_folds > 0:
            all_warnings.append(
                f"{neg_folds}/{len(finite_oos)} folds have OOS Sharpe "
                f"below {self._config.min_oos_sharpe}"
            )

        # Fingerprint
        fp_payload = json.dumps(
            {
                "config": self._config.to_dict(),
                "risk_free_rate": self._risk_free_rate,
                "oos_aggregation": aggregation,
                "n_folds": len(fold_results),
                "continuous_account": evidence,
                "oos_sharpe": composite["sharpe"],
                "fold_fingerprints": [fr.fingerprint for fr in fold_results],
            },
            sort_keys=True,
        )
        fingerprint = hashlib.sha256(fp_payload.encode()).hexdigest()[:16]

        return WalkForwardResult(
            folds=fold_results,
            config_dict=self._config.to_dict(),
            oos_aggregation=aggregation,
            continuous_account=evidence,
            risk_free_rate=self._risk_free_rate,
            oos_sharpe=composite["sharpe"],
            oos_cagr=composite["cagr"],
            oos_max_dd=composite["max_dd"],
            oos_returns=oos_returns,
            oos_nav=oos_nav,
            sharpe_ci_5pct=sharpe_ci[0] if sharpe_ci is not None else None,
            sharpe_ci_95pct=sharpe_ci[1] if sharpe_ci is not None else None,
            overfit_ratio=or_val,
            efficiency=eff_val,
            sharpe_decay=decay,
            deflated_sharpe=dsr_val,
            deflated_sharpe_reason=dsr_reason,
            deflated_sharpe_method=dsr_method,
            dsr_raw_completed_trials=dsr_raw_completed_trials,
            dsr_effective_trials=dsr_effective_trials,
            walk_forward_top_k_rank_failure_rate=rank_failure,
            rank_stability_available=rank_failure is not None,
            rank_stability_reason=rank_reason,
            fingerprint=fingerprint,
            warnings=all_warnings,
            mode=self.mode,
        )
