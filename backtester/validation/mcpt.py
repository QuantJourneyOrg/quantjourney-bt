# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""
Monte Carlo Permutation Test (MCPT) for strategy significance.

Answers the question that the Deflated Sharpe ratio and rank-stability
diagnostics do not: *is the strategy's performance distinguishable from
luck at all?*  The test builds an explicit null
distribution by re-scoring the strategy under permutations that destroy
the property under test, then ranks the real result inside that null:

    p = (1 + #{null ≥ observed}) / (n_permutations + 1)

The **signal-timing** mode shifts or block-permutes the complete weight
path against fixed instrument returns. Circular shift is the default:
it breaks calendar alignment while retaining the cyclic ordering and
nearly all turnover/holding-period structure. Full row permutation is
available only as an aggressive sensitivity null because it also
destroys persistence and turnover.

Like-for-like discipline: the observed
metric and every null metric are computed by the SAME reconstruction
(held weights × instrument returns, identical cost model). The engine's
own NAV Sharpe is reported alongside as a reference, never mixed into
the test statistic.

This is an IN-SAMPLE significance test. It complements — never replaces
— walk-forward OOS validation, the Deflated Sharpe ratio and
rank-stability diagnostics.

Usage::

    from backtester.validation import MCPTConfig, MCPTRunner

    config = MCPTConfig(n_permutations=1000, metric="sharpe", seed=2026)
    result = MCPTRunner(config).run_portfolio(strategy.portfolio_data)
    print(result.summary())
    result.save("reports/MyStrategy/validation")
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from backtester.portfolio.config import resolve_risk_free_rate
from backtester.utils.logger import logger
from backtester.validation.permutation import permute_bars, resample_weight_rows


def _check_seed(seed: object) -> None:
    """Accept only an integer seed: ``None`` would draw one from the operating system."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {seed!r}")


_METRICS = ("sharpe", "total_return", "profit_factor")


# ── Configuration ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class MCPTConfig:
    """
    Configuration for a Monte Carlo Permutation Test run.

    Attributes:
        mode: Permutation scheme —
              ``signal_timing``: shift or block-permute the complete
              weight path against fixed returns (H₀: calendar alignment
              carries no information).
              Entry point: ``MCPTRunner.run`` / ``run_portfolio``.
              ``bar_permutation``: permute price bars and recompute the
              strategy on each permuted market (H₀: the strategy
              exploits no temporal structure in prices). Entry point:
              ``MCPTRunner.run_bars``.
              ``training_process``: re-run the WHOLE research process
              (optimization included) on each permuted market (H₀: the
              search finds nothing beyond what it finds in noise).
              Entry point: ``MCPTRunner.run_training``.
        n_permutations: Size of the null distribution. 1000 gives a
              p-value resolution of ~0.001; below ~200 the tail estimate
              is too coarse to act on.
        metric: Test statistic computed on the reconstructed portfolio
              returns — ``sharpe`` (per-period), ``total_return`` or
              ``profit_factor``.
        cost_bps: Optional linear transaction cost in basis points
              applied to each path's own per-date turnover. None = gross
              returns. Full row permutation generally creates much more
              turnover and is therefore only a sensitivity null.
        weight_null: Signal-timing null method. ``circular_shift`` is the
              primary specification; ``block_permutation`` retains serial
              order inside blocks; ``row_permutation`` destroys serial
              persistence and turnover structure.
        block_size: Optional contiguous block length for
              ``block_permutation``. None chooses approximately sqrt(T).
        risk_free_rate: Annualized risk-free rate used by the ``sharpe``
              metric.
        seed: Run seed threaded into all permutations. Required and
              keyword-only: the library never picks a seed for the caller.
        store_null_paths: How many permuted NAV paths to keep for the
              chart of the paths in your own code (display only — the
              test statistic never uses them). 0 disables path storage.
    """

    mode: Literal["signal_timing", "bar_permutation", "training_process"] = "signal_timing"
    n_permutations: int = 1000
    metric: Literal["sharpe", "total_return", "profit_factor"] = "sharpe"
    cost_bps: float | None = None
    weight_null: Literal["circular_shift", "block_permutation", "row_permutation"] = (
        "circular_shift"
    )
    block_size: int | None = None
    risk_free_rate: float = field(default_factory=resolve_risk_free_rate)
    seed: int = field(kw_only=True)
    store_null_paths: int = 100

    def __post_init__(self) -> None:
        _check_seed(self.seed)
        resolve_risk_free_rate(self.risk_free_rate)
        if self.mode not in ("signal_timing", "bar_permutation", "training_process"):
            raise ValueError(
                "mode must be 'signal_timing', 'bar_permutation' or 'training_process'"
            )
        if self.n_permutations < 1:
            raise ValueError("n_permutations must be >= 1")
        if self.metric not in _METRICS:
            raise ValueError(f"metric must be one of {_METRICS}")
        if self.cost_bps is not None and self.cost_bps < 0:
            raise ValueError("cost_bps must be >= 0 or None")
        if self.weight_null not in ("circular_shift", "block_permutation", "row_permutation"):
            raise ValueError(
                "weight_null must be 'circular_shift', 'block_permutation' or 'row_permutation'"
            )
        if self.block_size is not None and self.block_size < 1:
            raise ValueError("block_size must be >= 1 or None")
        if self.store_null_paths < 0:
            raise ValueError("store_null_paths must be >= 0")
        # NumPy integers pass the checks but break the JSON fingerprint: store plain ints.
        for name in ("seed", "n_permutations", "store_null_paths", "block_size"):
            value = getattr(self, name)
            if isinstance(value, np.integer):
                object.__setattr__(self, name, int(value))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── Result ────────────────────────────────────────────────────────────


@dataclass
class MCPTResult:
    """Outcome of one MCPT run — null distribution, observed metric, p-value."""

    mode: str
    metric: str
    observed: float
    p_value: float | None
    z_score: float
    null_distribution: np.ndarray
    n_permutations: int
    n_null_finite: int
    seed: int
    periods_per_year: int
    config_dict: dict[str, Any]
    observed_annualized: float | None = None
    engine_nav_sharpe: float | None = None
    # Display-only equity paths for your own chart (never part of the test
    # statistic): observed NAV, a sample of permuted NAVs, shared index.
    observed_nav: np.ndarray | None = None
    null_nav_paths: np.ndarray | None = None
    nav_index: pd.Index | None = None
    warnings: list[str] = field(default_factory=list)
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if not self.fingerprint:
            payload = json.dumps(
                {
                    "config": self.config_dict,
                    "observed": self.observed,
                    "p_value": self.p_value,
                    "n_null_finite": self.n_null_finite,
                },
                sort_keys=True,
            )
            self.fingerprint = hashlib.sha256(payload.encode()).hexdigest()[:16]

    # ── Interpretation ────────────────────────────────────────────────

    @property
    def verdict(self) -> str:
        """Plain-language reading of the p-value."""
        if self.p_value is None or not math.isfinite(self.p_value):
            return "p-value unavailable"
        evidence = {
            "signal_timing": "calendar-alignment skill",
            "bar_permutation": "exploitable temporal structure",
            "training_process": "research-process skill",
        }.get(self.mode, "skill")
        if self.p_value < 0.01:
            return f"strong evidence of {evidence} (p < 0.01)"
        if self.p_value < 0.05:
            return f"evidence of {evidence} (p < 0.05)"
        if self.p_value < 0.10:
            return "weak evidence — borderline (p < 0.10)"
        return "consistent with luck (p >= 0.10)"

    def null_quantiles(self) -> dict[str, float]:
        finite = self.null_distribution[np.isfinite(self.null_distribution)]
        if finite.size == 0:
            return {}
        qs = (1, 5, 25, 50, 75, 95, 99)
        vals = np.percentile(finite, qs)
        return {f"q{q:02d}": float(v) for q, v in zip(qs, vals, strict=True)}

    def summary(self) -> str:
        """Human-readable summary block (mirrors WalkForwardResult.summary style)."""
        lines = [
            "═" * 64,
            "Monte Carlo Permutation Test (MCPT)",
            "═" * 64,
            f"Mode:               {self.mode}",
            f"Metric:             {self.metric}",
            f"Permutations:       {self.n_permutations} ({self.n_null_finite} finite)",
            f"Seed:               {self.seed}",
            "─" * 64,
            f"Observed {self.metric}:    {self.observed:.4f}"
            + (
                f"  (annualized: {self.observed_annualized:.2f})"
                if self.observed_annualized is not None
                else ""
            ),
        ]
        if self.mode == "signal_timing":
            lines.insert(4, f"Weight null:        {self.config_dict.get('weight_null')}")
        q = self.null_quantiles()
        if q:
            lines.append(
                f"Null distribution:  median {q['q50']:.4f}, "
                f"5–95% [{q['q05']:.4f}, {q['q95']:.4f}], "
                f"99% {q['q99']:.4f}"
            )
        lines += [
            f"z-score vs null:    {self.z_score:.2f}",
            f"p-value:            {self.p_value:.4f}"
            if self.p_value is not None
            else "p-value unavailable",
            f"Verdict:            {self.verdict}",
        ]
        if self.engine_nav_sharpe is not None:
            lines.append(
                f"Engine NAV Sharpe:  {self.engine_nav_sharpe:.4f} per period "
                "(reference only — test uses its own like-for-like reconstruction)"
            )
        lines.append("─" * 64)
        lines.append("NOTE: MCPT is an in-sample significance test. Combine with")
        lines.append("walk-forward OOS, Deflated Sharpe and rank stability before trusting it.")
        for w in self.warnings:
            lines.append(f"WARNING: {w}")
        lines.append("═" * 64)
        return "\n".join(lines)

    # ── Persistence ───────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (full null distribution goes to CSV, not here)."""
        return {
            "mode": self.mode,
            "metric": self.metric,
            "observed": self.observed,
            "observed_annualized": self.observed_annualized,
            "p_value": self.p_value,
            "z_score": self.z_score,
            "n_permutations": self.n_permutations,
            "n_null_finite": self.n_null_finite,
            "null_quantiles": self.null_quantiles(),
            "engine_nav_sharpe": self.engine_nav_sharpe,
            "periods_per_year": self.periods_per_year,
            "seed": self.seed,
            "verdict": self.verdict,
            "config": self.config_dict,
            "warnings": self.warnings,
            "fingerprint": self.fingerprint,
        }

    def save(self, output_dir: str | Path) -> dict[str, Path]:
        """
        Persist the run to ``output_dir`` as plain text files:

        - ``mcpt.json`` — metrics, p-value, quantiles, config, fingerprint
        - ``mcpt_null_distribution.csv`` — full null distribution

        The method writes no pickle and no figure. Draw the null
        distribution or an equity fan from the result in your own code.

        Returns a dict of artifact name → written path.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}

        json_path = out / "mcpt.json"
        json_path.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=True))
        written["json"] = json_path

        csv_path = out / "mcpt_null_distribution.csv"
        pd.Series(self.null_distribution, name=f"null_{self.metric}").to_csv(
            csv_path, index_label="permutation"
        )
        written["csv"] = csv_path

        logger.info(f"[MCPT] Saved artifacts to {out}")
        return written


# ── Runner ────────────────────────────────────────────────────────────


class MCPTRunner:
    """
    Executes a Monte Carlo Permutation Test on a completed backtest.

    Three entry points:

    - ``run(weights, instrument_returns, ...)`` — pure, engine-agnostic.
    - ``run_portfolio(portfolio_data, ...)`` — convenience wrapper that
      reads the realized end-of-session weights and close-price returns
      from a PortfolioData produced by a weight-mode backtest.
    - ``run_bars`` and ``run_training`` — recompute the strategy or the
      complete research process on bar-permuted markets.
    """

    def __init__(self, config: MCPTConfig) -> None:
        self._config = config

    # ── Public API ────────────────────────────────────────────────────

    def run(
        self,
        weights: pd.DataFrame,
        instrument_returns: pd.DataFrame,
        *,
        periods_per_year: int = 252,
        engine_nav_sharpe: float | None = None,
    ) -> MCPTResult:
        """
        Run the signal-timing MCPT.

        Args:
            weights: Target weights per date (decided at t, held over
                     t+1). Must be fully finite; columns = instruments.
            instrument_returns: Per-instrument simple returns aligned to
                     the same calendar. Leading NaNs allowed; a NaN
                     return under a non-zero held weight makes that
                     date's portfolio return NaN (dropped from the
                     metric) rather than a fabricated zero.
            periods_per_year: Return cadence, for annualized display.
            engine_nav_sharpe: Optional per-period Sharpe from the
                     engine NAV, reported as reference.
        """
        cfg = self._require_mode("signal_timing")
        W, R = self._align(weights, instrument_returns)
        common = np.isfinite(R).all(axis=1)
        if common.sum() < 2:
            raise ValueError("Insufficient common sessions")

        rf_per_period = cfg.risk_free_rate / float(periods_per_year)
        observed_returns = self._portfolio_returns(W, R)[common]
        observed = self._metric_from_returns(observed_returns, rf_per_period)

        n_rows = int(common.sum())
        aligned_weights = pd.DataFrame(W, index=weights.index, columns=weights.columns)
        n_paths = min(cfg.store_null_paths, cfg.n_permutations)
        null_paths = np.empty((n_paths, n_rows)) if n_paths else None

        rng = np.random.default_rng(cfg.seed)
        null = np.empty(cfg.n_permutations, dtype=float)
        for i in range(cfg.n_permutations):
            null_weights = resample_weight_rows(
                aligned_weights,
                method=cfg.weight_null,
                rng=rng,
                block_size=cfg.block_size,
            ).to_numpy(dtype=float)
            perm_returns = self._portfolio_returns(null_weights, R)[common]
            null[i] = self._metric_from_returns(perm_returns, rf_per_period)
            if null_paths is not None and i < n_paths:
                null_paths[i] = self._display_nav(perm_returns)

        return self._finalize(
            observed,
            null,
            periods_per_year=periods_per_year,
            metric_is_per_period_sharpe=cfg.metric == "sharpe",
            engine_nav_sharpe=engine_nav_sharpe,
            observed_nav=self._display_nav(observed_returns) if n_paths else None,
            null_nav_paths=null_paths,
            nav_index=weights.index[common] if n_paths else None,
            excluded=int((~common).sum()),
            ragged=int(np.argmax(common)),
        )

    def run_bars(
        self,
        prices: pd.DataFrame,
        weight_fn: Callable[[pd.DataFrame], pd.DataFrame],
        *,
        periods_per_year: int = 252,
    ) -> MCPTResult:
        """
        Run the bar-permutation MCPT (Masters-style, in-sample).

        H₀: *the strategy exploits no temporal structure in prices.*
        Each draw permutes the log-return bars of the price frame
        (jointly across instruments — cross-asset correlation preserved,
        see ``permute_bars``), recomputes the strategy on the permuted
        market, and scores it there.

        Args:
            prices: Price frame (dates × instruments); leading NaNs
                    allowed, interior gaps must be ffilled first.
            weight_fn: Pure function prices → target weights (dates ×
                    instruments). It must derive EVERYTHING from the
                    frame it receives — any global state smuggles the
                    real market into the null. It is called once per
                    permutation, so keep it vectorized.
            periods_per_year: Return cadence, for annualized display.
        """
        cfg = self._require_mode("bar_permutation")
        rf_per_period = cfg.risk_free_rate / float(periods_per_year)

        if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
            raise ValueError("Expected distinct ordered sessions")
        common = np.isfinite(prices.pct_change(fill_method=None).to_numpy(dtype=float)).all(axis=1)
        if not len(common) or not common.any():
            raise ValueError("Insufficient common sessions")
        # A complete opening row represents initial cash before any exposure.
        common[0] = bool(np.isfinite(prices.iloc[0]).all())
        observed_returns = self._strategy_returns_on(prices, weight_fn)[common]
        observed = self._metric_from_returns(observed_returns, rf_per_period)

        n_rows = int(common.sum())
        n_paths = min(cfg.store_null_paths, cfg.n_permutations)
        null_paths = np.empty((n_paths, n_rows)) if n_paths else None

        rng = np.random.default_rng(cfg.seed)
        null = np.empty(cfg.n_permutations, dtype=float)
        for i in range(cfg.n_permutations):
            permuted = permute_bars(prices, rng=rng)
            perm_returns = self._strategy_returns_on(permuted, weight_fn)[common]
            null[i] = self._metric_from_returns(perm_returns, rf_per_period)
            if null_paths is not None and i < n_paths:
                null_paths[i] = self._display_nav(perm_returns)

        return self._finalize(
            observed,
            null,
            periods_per_year=periods_per_year,
            metric_is_per_period_sharpe=cfg.metric == "sharpe",
            observed_nav=self._display_nav(observed_returns) if n_paths else None,
            null_nav_paths=null_paths,
            nav_index=prices.index[common] if n_paths else None,
            ragged=int(np.argmax(common)),
            excluded=int((~common).sum()),
        )

    def run_training(
        self,
        prices: pd.DataFrame,
        train_fn: Callable[[pd.DataFrame], float],
        *,
        periods_per_year: int = 252,
    ) -> MCPTResult:
        """
        Run the training-process MCPT on the complete research process.

        H₀: *the entire research process — optimization and selection
        included — finds nothing it would not also find in structureless
        data.*  ``train_fn`` must encapsulate the WHOLE process (e.g.
        run the parameter search and return the selected candidate's
        score, in the units of ``config.metric``); it is executed once
        on the real prices and once per permuted market.

        This is expensive by construction (n_permutations full searches).
        The observed market and every permuted market must use the same
        search space, trial budget, pruning policy, stopping rule and
        winner-selection logic. To reduce compute, reduce that budget
        symmetrically for both sides or reduce n_permutations. Progress is
        logged every 10 permutations.

        Config caveats: ``metric`` only labels what ``train_fn`` returns
        (the scoring lives inside ``train_fn``), and ``cost_bps`` /
        ``store_null_paths`` are ignored in this mode.
        """
        cfg = self._require_mode("training_process")

        observed = float(train_fn(prices))

        rng = np.random.default_rng(cfg.seed)
        null = np.empty(cfg.n_permutations, dtype=float)
        for i in range(cfg.n_permutations):
            permuted = permute_bars(prices, rng=rng)
            null[i] = float(train_fn(permuted))
            if (i + 1) % 10 == 0:
                logger.info(
                    f"[MCPT] training_process: {i + 1}/{cfg.n_permutations} "
                    "permuted searches complete"
                )

        return self._finalize(
            observed,
            null,
            periods_per_year=periods_per_year,
            metric_is_per_period_sharpe=False,
        )

    def run_portfolio(
        self,
        portfolio_data: Any,  # PortfolioData — avoid circular import
        *,
        price_field: str = "close",
    ) -> MCPTResult:
        """
        Run the signal-timing MCPT on a weight-mode backtest result.

        Reads ``portfolio_data.weights`` and builds instrument returns from
        ``portfolio_data.instruments`` prices.  These weights are the
        realized end-of-session weights of the ledger: they include price
        drift and the cash buffer, so they are not the target weights.
        With ``cost_bps`` the cost is charged on every change of these
        weights, which includes price drift between rebalances.
        """
        weights = getattr(portfolio_data, "weights", None)
        if weights is None or weights.empty:
            raise ValueError(
                "MCPT signal_timing needs portfolio_data.weights — run a "
                "weight-mode backtest first (execution_mode='weights')"
            )
        prices = portfolio_data.instruments.get_prices(price_field)
        instrument_returns = prices.pct_change(fill_method=None)

        periods_per_year = max(int(getattr(portfolio_data, "periods_per_year", 252)), 1)

        engine_nav_sharpe = None
        nav_returns = getattr(portfolio_data, "returns_for_metrics", None)
        if nav_returns is not None and len(nav_returns) > 2:
            sd = float(nav_returns.std(ddof=1))
            if sd > 0 and nav_returns.max() > nav_returns.min():
                rf = self._config.risk_free_rate / float(periods_per_year)
                engine_nav_sharpe = (float(nav_returns.mean()) - rf) / sd

        return self.run(
            weights,
            instrument_returns,
            periods_per_year=periods_per_year,
            engine_nav_sharpe=engine_nav_sharpe,
        )

    # ── Internals ─────────────────────────────────────────────────────

    def _require_mode(self, expected: str) -> MCPTConfig:
        cfg = self._config
        if cfg.mode != expected:
            raise ValueError(
                f"this entry point runs mode='{expected}' but the config "
                f"says mode='{cfg.mode}' — construct MCPTConfig(mode="
                f"'{expected}') or call the matching runner method"
            )
        return cfg

    def _strategy_returns_on(
        self,
        prices: pd.DataFrame,
        weight_fn: Callable[[pd.DataFrame], pd.DataFrame],
    ) -> np.ndarray:
        """Recompute the strategy on a (real or permuted) market and
        reconstruct its portfolio returns — one scoring path for the
        observed run and every null draw."""
        weights = weight_fn(prices)
        if not isinstance(weights, pd.DataFrame):
            raise ValueError("weight_fn must return a DataFrame of target weights")
        weights = weights.reindex(index=prices.index, columns=prices.columns)
        W = weights.to_numpy(dtype=float)
        if not np.isfinite(W).all():
            raise ValueError(
                "weight_fn produced non-finite weights; fill warm-up rows with 0.0, not NaN"
            )
        R = prices.pct_change(fill_method=None).to_numpy(dtype=float)
        return self._portfolio_returns(W, R)

    def _finalize(
        self,
        observed: float,
        null: np.ndarray,
        *,
        periods_per_year: int,
        metric_is_per_period_sharpe: bool,
        engine_nav_sharpe: float | None = None,
        observed_nav: np.ndarray | None = None,
        null_nav_paths: np.ndarray | None = None,
        nav_index: pd.Index | None = None,
        excluded: int = 0,
        ragged: int = 0,
    ) -> MCPTResult:
        """Rank the observed metric in the null and assemble the result —
        shared by all three modes."""
        cfg = self._config

        # NaN draws invalidate inference. Infinite draws
        # (possible for profit_factor) stay in the ranking — dropping them
        # would bias the p-value downward.
        rank_null = null[~np.isnan(null)]
        finite_null = null[np.isfinite(null)]
        warnings: list[str] = []
        if excluded:
            warnings.append(
                f"Common calendar excluded {excluded} sessions. ragged head sessions {ragged}"
            )
        if cfg.mode == "signal_timing" and cfg.weight_null == "row_permutation":
            warning = (
                "row_permutation destroys serial persistence, holding periods and "
                "turnover structure; treat it as an aggressive sensitivity null"
            )
            if cfg.cost_bps:
                warning += (
                    "; with cost_bps it may charge the null far more turnover than "
                    "the observed strategy"
                )
            warnings.append(warning)
        n_dropped = cfg.n_permutations - rank_null.size
        if n_dropped:
            warnings.append(
                f"{n_dropped}/{cfg.n_permutations} permutations produced a "
                "NaN metric. The permutation test failed"
            )

        if math.isnan(observed) or n_dropped or np.isnan(null).any() or rank_null.size == 0:
            p_value = None
            z = float("nan")
            warnings.append("Incomplete observed or null metric. The p-value is unavailable")
        else:
            # Add-one (never-zero) right-tail p-value for higher-is-better
            # metrics. observed may be ±inf (e.g. profit_factor with zero
            # losses): the rank comparison handles it — +inf ties only
            # with +inf null draws; the z-score is NaN in that case.
            p_value = (1.0 + float((rank_null >= observed).sum())) / (rank_null.size + 1.0)
            null_std = float(finite_null.std(ddof=1)) if finite_null.size > 1 else 0.0
            z = (
                (observed - float(finite_null.mean())) / null_std
                if null_std > 0 and math.isfinite(observed)
                else float("nan")
            )

        observed_ann = (
            observed * math.sqrt(periods_per_year)
            if metric_is_per_period_sharpe and math.isfinite(observed)
            else None
        )

        result = MCPTResult(
            mode=cfg.mode,
            metric=cfg.metric,
            observed=float(observed),
            observed_annualized=observed_ann,
            p_value=p_value,
            z_score=float(z),
            null_distribution=null,
            n_permutations=cfg.n_permutations,
            n_null_finite=int(finite_null.size),
            seed=cfg.seed,
            periods_per_year=int(periods_per_year),
            config_dict=cfg.to_dict(),
            engine_nav_sharpe=engine_nav_sharpe,
            observed_nav=observed_nav,
            null_nav_paths=null_nav_paths,
            nav_index=nav_index,
            warnings=warnings,
        )

        logger.info(
            f"[MCPT] {cfg.mode}: observed {cfg.metric}={observed:.4f}, "
            f"p={p_value} over {rank_null.size} permutations — {result.verdict}"
        )
        return result

    def _align(
        self, weights: pd.DataFrame, instrument_returns: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate and align both frames to (dates × instruments) arrays."""
        missing = [c for c in weights.columns if c not in instrument_returns.columns]
        if missing:
            raise ValueError(f"instrument_returns is missing columns present in weights: {missing}")
        for table in (weights, instrument_returns):
            if (
                not table.index.is_unique
                or not table.index.is_monotonic_increasing
                or not table.columns.is_unique
            ):
                raise ValueError("Expected distinct instruments and unique ordered dates")
        rets = instrument_returns.reindex(index=weights.index, columns=weights.columns)

        W = weights.to_numpy(dtype=float)
        if not np.isfinite(W).all():
            raise ValueError("weights must be fully finite for MCPT")
        R = rets.to_numpy(dtype=float)
        return W, R

    def _metric_from_returns(self, returns: np.ndarray, rf_per_period: float) -> float:
        """
        Metric of one reconstructed portfolio return series (observed or
        permuted) — the single scoring path shared by the observed run
        and every null draw.
        """
        returns = returns[np.isfinite(returns)]
        if returns.size < 3:
            return float("nan")

        metric = self._config.metric
        if metric == "sharpe":
            from backtester.portfolio.calc.risk import sample_sharpe

            return sample_sharpe(returns, rf_per_period)
        if metric == "total_return":
            return float(np.prod(1.0 + returns) - 1.0)
        # profit_factor
        gains = float(returns[returns > 0].sum())
        losses = float(-returns[returns < 0].sum())
        if losses == 0.0:
            return float("inf") if gains > 0 else float("nan")
        return gains / losses

    def _portfolio_returns(self, W: np.ndarray, R: np.ndarray) -> np.ndarray:
        """
        Reconstruct per-period portfolio returns from target weights.

        Held weights are the previous row's targets (decide at t, earn
        r[t+1]). A NaN instrument return under a non-zero held weight
        poisons that date (NaN, later dropped) — never a phantom zero.
        Zero-weight NaNs contribute nothing.
        """
        held = np.vstack([np.zeros((1, W.shape[1])), W[:-1]])
        finite_r = np.isfinite(R)

        contrib = np.where(finite_r, held * np.where(finite_r, R, 0.0), 0.0)
        gross: np.ndarray = contrib.sum(axis=1)
        poisoned = ((held != 0.0) & ~finite_r).any(axis=1)
        gross[poisoned] = np.nan

        cost_bps = self._config.cost_bps
        if cost_bps:
            turnover = np.abs(np.diff(W, axis=0)).sum(axis=1)
            turnover = np.concatenate([[np.abs(W[0]).sum()], turnover])
            gross = gross - turnover * cost_bps * 1e-4
        return gross

    @staticmethod
    def _display_nav(returns: np.ndarray) -> np.ndarray:
        """
        Cumulative NAV path for display ONLY. Non-finite
        return dates render flat — acceptable for display, which is why
        these paths never feed the test statistic or any P&L number.
        """
        return np.cumprod(np.where(np.isfinite(returns), 1.0 + returns, 1.0))
