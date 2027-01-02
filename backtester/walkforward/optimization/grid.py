"""
Grid Search Optimizer — exhaustive Cartesian-product parameter sweep.

Evaluates all combinations in ``param_grid``, optionally capped at
``max_combinations`` (random subsample when the grid is too large).

Copyright (c) 2026 QuantJourney.
Updated: 07.2026.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

import inspect
import itertools
import logging
import math
import random
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from backtester.portfolio.config import resolve_risk_free_rate
from backtester.sdk.client import MissingCredentialsError
from backtester.walkforward.optimization.result import (
    OptimizationResult,
    TrialRecord,
)

logger = logging.getLogger(__name__)


def _window_inputs(config: dict[str, Any], start: str, end: str) -> dict[str, Any]:
    """Pass only the requested local observations to the user factory."""
    from backtester.local_data import _read_observations

    result = dict(config)
    csv = result.get("data_csv")
    if csv is not None and result.get("local_data") is not None:
        raise ValueError("Specify only one of local_data and data_csv")
    data = csv if csv is not None else result.get("local_data")
    if data is not None:
        frame, *_ = _read_observations(data, "csv" if csv is not None else None)
        days = pd.to_datetime(frame["date"], utc=True, errors="raise")
        keep = days.between(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"))
        result.pop("data_csv", None)
        result["local_data"] = frame.loc[keep].copy()
    benchmark = result.get("benchmark_returns")
    if isinstance(benchmark, pd.Series):
        result["benchmark_returns"] = benchmark.sort_index().loc[start:end].copy()
    return result


def _validate_sessions(
    nav: pd.Series, train_start: str, train_end: str, expected_sessions: Any = None
) -> None:
    if not isinstance(nav, pd.Series) or not isinstance(nav.index, pd.DatetimeIndex):
        raise ValueError("A trial must return dated account values")

    def normalize(dates: Any) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).tz_localize(None)

    actual = normalize(nav.index)
    start, end = normalize([train_start, train_end]).normalize()
    expected = (
        pd.bdate_range(start, end) if expected_sessions is None else normalize(expected_sessions)
    )
    expected = expected[(expected.normalize() >= start) & (expected.normalize() <= end)]
    if (
        not len(actual)
        or actual.hasnans
        or not actual.is_unique
        or not actual.is_monotonic_increasing
        or not actual.equals(expected)
    ):
        raise ValueError("NAV dates differ from the required sessions")
    if not np.isfinite(nav.to_numpy(dtype=float)).all():
        raise ValueError("Incomplete NAV")


class GridSearchOptimizer:
    """
    Exhaustive grid search over a discrete parameter space.

    Usage::

        optimizer = GridSearchOptimizer(
            param_grid={"fast": [10, 20, 50], "slow": [100, 150, 200]},
            objective="sharpe",
        )
        result = optimizer.optimize_fn(evaluate_fn)

    ``evaluate_fn(params: dict) -> float`` should return the objective
    value (higher is better by default).
    """

    def __init__(
        self,
        param_grid: dict[str, list] | None = None,
        objective: str = "sharpe",
        max_combinations: int = 500,
        seed: int = 42,
        **kwargs: Any,
    ) -> None:
        self._param_grid = param_grid or {}
        if objective != "sharpe" or kwargs.get("direction", "maximize") != "maximize":
            raise ValueError("Only maximum Sharpe has walk-forward inference")
        self._objective = objective
        if type(max_combinations) is not int or max_combinations < 1:
            raise ValueError("max_combinations must be a positive integer")
        self._max_combinations = max_combinations
        self._seed = seed

    # ── Combination builder ───────────────────────────────────────────

    def _build_combos(self) -> tuple[list[str], list[tuple]]:
        """Cartesian product, subsampled at max_combinations."""
        keys = list(self._param_grid.keys())
        values = list(self._param_grid.values())
        size = math.prod(len(pool) for pool in values)
        if size <= self._max_combinations:
            return keys, list(itertools.product(*values))
        rng = random.Random(self._seed)
        try:
            indices = rng.sample(range(size), self._max_combinations)
        except OverflowError:
            # range length can exceed the platform integer size.
            picked: dict[int, None] = {}
            while len(picked) < self._max_combinations:
                picked[rng.randrange(size)] = None
            indices = list(picked)
        combos = []
        for index in indices:
            parts = []
            for pool in reversed(values):
                index, remainder = divmod(index, len(pool))
                parts.append(pool[remainder])
            combos.append(tuple(reversed(parts)))
        return keys, combos

    def _finalize(
        self,
        trials: list[TrialRecord],
        best_params: dict[str, Any],
        best_score: float,
        elapsed: float,
    ) -> OptimizationResult:
        """Build the OptimizationResult, flagging total failure loudly."""
        records = []
        for tr in trials:
            records.append({**tr.params, "objective": tr.value})
        results_df = pd.DataFrame(records)

        n_completed = sum(1 for t in trials if t.state == "COMPLETE")
        n_failed = sum(1 for t in trials if t.state == "FAIL")
        all_failed = bool(trials) and n_completed == 0

        if all_failed:
            logger.error(
                "GridSearchOptimizer: ALL %d trials failed — best_params is "
                "empty and the fold will run unoptimized. Check the "
                "backtester_factory / evaluate_fn errors logged above.",
                len(trials),
            )

        return OptimizationResult(
            best_params=best_params,
            best_objective=float(best_score) if n_completed else float("nan"),
            n_evaluated=len(trials),
            elapsed_seconds=elapsed,
            all_results=results_df,
            trials=trials,
            n_completed=n_completed,
            n_failed=n_failed,
            all_trials_failed=all_failed,
        )

    # ── Sync API ──────────────────────────────────────────────────────

    def optimize_fn(
        self,
        evaluate_fn: Callable[[dict[str, Any]], float],
    ) -> OptimizationResult:
        """
        Run grid search using a synchronous evaluation function.

        Args:
            evaluate_fn: ``params -> objective_value`` (higher = better).

        Returns:
            OptimizationResult with best params, objective, and all trial data.
        """
        t0 = time.time()
        keys, all_combos = self._build_combos()

        trials: list[TrialRecord] = []
        best_score = -np.inf
        best_params: dict[str, Any] = {}

        for i, combo in enumerate(all_combos):
            params = dict(zip(keys, combo, strict=True))
            reason = None
            trial_t0 = time.time()
            try:
                score = float(evaluate_fn(params))
                if not np.isfinite(score):
                    raise ValueError("Undefined objective")
                state = "COMPLETE"
            except Exception as e:
                MissingCredentialsError.reraise_if_required(e)
                logger.warning("Grid trial %d failed for %s: %s", i, params, e)
                score = -np.inf
                reason = str(e)
                state = "FAIL"

            trials.append(
                TrialRecord(
                    number=i,
                    params=params,
                    value=score,
                    duration_seconds=time.time() - trial_t0,
                    state=state,
                    reason=reason,
                )
            )

            if state == "COMPLETE" and score > best_score:
                best_score = score
                best_params = params.copy()

        return self._finalize(trials, best_params, best_score, time.time() - t0)

    # ── Async API (walk-forward integration) ──────────────────────────

    async def optimize(
        self,
        backtester_factory: Callable[..., Any],
        train_start: str,
        train_end: str,
        base_config: dict[str, Any],
        *,
        expected_sessions: Any = None,
        risk_free_rate: float | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> OptimizationResult:
        """
        Protocol-compatible async grid search.

        Each trial's backtest is awaited directly on the caller's event
        loop — never via ``loop.run_until_complete`` (which raises
        ``RuntimeError`` inside a running loop and used to silently fail
        every trial).
        """
        t0 = time.time()
        keys, all_combos = self._build_combos()

        trials: list[TrialRecord] = []
        best_score = -np.inf
        best_params: dict[str, Any] = {}

        for i, combo in enumerate(all_combos):
            if cancel_check and cancel_check():
                logger.info("GridSearchOptimizer: cancelled after %d trials", i)
                break

            params = dict(zip(keys, combo, strict=True))
            reason = None
            trial_t0 = time.time()
            try:
                score = await self._evaluate_backtest(
                    backtester_factory,
                    params,
                    train_start,
                    train_end,
                    base_config,
                    risk_free_rate,
                    expected_sessions,
                )
                if not np.isfinite(score):
                    raise ValueError("Undefined objective")
                state = "COMPLETE"
            except Exception as e:
                MissingCredentialsError.reraise_if_required(e)
                logger.warning("Grid trial %d failed for %s: %s", i, params, e)
                score = -np.inf
                reason = str(e)
                state = "FAIL"

            trials.append(
                TrialRecord(
                    number=i,
                    params=params,
                    value=score,
                    duration_seconds=time.time() - trial_t0,
                    state=state,
                    reason=reason,
                )
            )

            if state == "COMPLETE" and score > best_score:
                best_score = score
                best_params = params.copy()

            if progress_callback:
                progress_callback(
                    {
                        "trial": i,
                        "total": len(all_combos),
                        "value": score,
                        "best": best_score,
                        "params": params,
                        "elapsed": round(time.time() - t0, 1),
                    }
                )

        return self._finalize(trials, best_params, best_score, time.time() - t0)

    @staticmethod
    async def _evaluate_backtest(
        backtester_factory: Callable[..., Any],
        params: dict[str, Any],
        train_start: str,
        train_end: str,
        base_config: dict[str, Any],
        risk_free_rate: float | None = None,
        expected_sessions: Any = None,
    ) -> float:
        """Run one IS backtest for a param combo and return its Sharpe."""
        merged = {
            **base_config,
            **params,
            "backtest_period": {"start": train_start, "end": train_end},
        }
        bt = backtester_factory(**_window_inputs(merged, train_start, train_end))
        # Same resolution as FoldRunner: the real Backtester exposes
        # run_strategy(), lightweight test doubles expose run().
        runner = getattr(bt, "run_strategy", None) or getattr(bt, "run", None)
        if runner is None:
            raise ValueError("backtester_factory result must provide run_strategy() or run()")
        run_result = runner()
        if inspect.isawaitable(run_result):
            await run_result
        if getattr(bt.portfolio_data, "stale_mark_exposure", {}).get("blocked"):
            raise ValueError("Unverified valuation cannot enter trial rankings")
        nav = bt.portfolio_data.net_asset_value
        _validate_sessions(nav, train_start, train_end, expected_sessions)
        from backtester.portfolio.calc.risk import sample_sharpe

        returns = nav.pct_change(fill_method=None).iloc[1:]
        periods = max(1, int(getattr(bt.portfolio_data, "periods_per_year", 252)))
        rate = resolve_risk_free_rate(
            risk_free_rate, getattr(bt.portfolio_data, "risk_free_rate", None)
        )
        return sample_sharpe(returns.to_numpy(dtype=float), rate / periods, periods)
