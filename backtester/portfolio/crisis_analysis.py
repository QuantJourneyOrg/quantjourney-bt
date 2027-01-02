# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""
Crisis / Interesting-Times Analysis
====================================

Loads crisis period definitions from a JSON config and computes
strategy performance during each historical stress event.

Output
------
``compute_crisis_analysis(returns, benchmark_returns, config_path)``
returns a dict with:

* ``summary``   – list[dict], one row per period, ready for tabular
  display.
* ``details``   – dict[period_name → dict] with the full per-period
  analytics.
* ``overlapping_count`` – how many periods overlapped with the
  strategy's date range.

The default config is ``backtester/metrics/configs/crisis_periods.json``.
It ships as package data and is user-editable. Custom configs can be
passed at runtime.

Usage::

    from backtester.portfolio.crisis_analysis import compute_crisis_analysis

    crises = compute_crisis_analysis(strategy_returns, benchmark_returns)
    for row in crises["summary"]:
        print(row["Period"], row["Return"], row["Max DD"], row["Benchmark"])
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtester.portfolio.config import resolve_risk_free_rate

# ═══════════════════════════════════════════════════════════════════════════
# DEFAULT CONFIG PATH (ships with the package)
# ═══════════════════════════════════════════════════════════════════════════

_DEFAULT_CONFIG = (
    Path(__file__).resolve().parent.parent / "metrics" / "configs" / "crisis_periods.json"
)


# ═══════════════════════════════════════════════════════════════════════════
# DATA-CLASSES
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class CrisisPeriod:
    """Single historical crisis/event definition."""

    name: str
    start: pd.Timestamp
    end: pd.Timestamp
    category: str = "market_crash"


@dataclass
class CrisisPeriodResult:
    """Analytics for one crisis period."""

    name: str
    category: str
    start: str
    end: str
    trading_days: int
    # strategy
    strategy_return: float
    strategy_vol: float
    strategy_max_dd: float
    strategy_sharpe: float
    strategy_worst_day: float
    strategy_best_day: float
    # benchmark (may be None)
    benchmark_return: float | None = None
    benchmark_vol: float | None = None
    benchmark_max_dd: float | None = None
    # relative
    excess_return: float | None = None
    beta_during: float | None = None
    coverage_sessions: int = 0
    expected_sessions: int = 0
    benchmark_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


# ═══════════════════════════════════════════════════════════════════════════
# LOADING
# ═══════════════════════════════════════════════════════════════════════════


def load_crisis_periods(
    config_path: str | Path | None = None,
    include_regimes: bool = False,
) -> list[CrisisPeriod]:
    """Load crisis periods from JSON config.

    Parameters
    ----------
    config_path : str or Path, optional
        Custom JSON config.  Falls back to the bundled default.  A path
        that does not exist raises ``FileNotFoundError``.
    include_regimes : bool
        If True, also include the broader "regime" definitions.

    Returns
    -------
    list[CrisisPeriod]
        Sorted chronologically.
    """
    path = Path(config_path) if config_path is not None else _DEFAULT_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"crisis period file not found: {path}")

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    periods: list[CrisisPeriod] = []
    for section_key in ("periods",) + (("regimes",) if include_regimes else ()):
        section = raw.get(section_key, {})
        for name, spec in section.items():
            periods.append(
                CrisisPeriod(
                    name=name,
                    start=pd.Timestamp(spec["start"]),
                    end=pd.Timestamp(spec["end"]),
                    category=spec.get("category", "other"),
                )
            )

    periods.sort(key=lambda p: p.start)
    return periods


# ═══════════════════════════════════════════════════════════════════════════
# PER-PERIOD ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════


def _annualize_sharpe(returns: pd.Series, risk_free_rate: float | None = None) -> float:
    """Annualized Sharpe from daily returns with an annual arithmetic hurdle."""
    from backtester.portfolio.calc.risk import sample_sharpe

    return sample_sharpe(
        returns.to_numpy(dtype=float), resolve_risk_free_rate(risk_free_rate) / 252, 252
    )


def _max_drawdown(returns: pd.Series) -> float:
    """Max drawdown from a daily returns series."""
    cum = (1 + returns).cumprod()
    dd = cum / cum.cummax().clip(lower=1.0) - 1
    return float(dd.min()) if len(dd) > 0 else 0.0


def _analyze_period(
    period: CrisisPeriod,
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series | None,
    risk_free_rate: float | None = None,
) -> CrisisPeriodResult | None:
    """Compute stats for a single crisis period."""
    # Match timezone of the returns index
    start, end = period.start, period.end
    idx_tz = getattr(strategy_returns.index, "tz", None)
    if idx_tz is not None and start.tzinfo is None:
        start = start.tz_localize(idx_tz)
        end = end.tz_localize(idx_tz)
    elif idx_tz is None and start.tzinfo is not None:
        start = start.tz_localize(None)
        end = end.tz_localize(None)

    strat = strategy_returns.loc[start:end].dropna()
    strat = strat[strat.index > start]
    expected = pd.bdate_range(start, end, inclusive="right")
    if len(strat) < 2:
        return None  # no overlap

    bench = None
    if benchmark_returns is not None:
        bench = benchmark_returns.loc[start:end].dropna()
        bench = bench[bench.index > start]
        if not bench.index.equals(strat.index):
            bench = None

    strat_cum = float((1 + strat).to_numpy().prod()) - 1.0
    strat_vol = float(strat.std() * np.sqrt(252)) if len(strat) > 1 else 0.0

    result = CrisisPeriodResult(
        name=period.name,
        coverage_sessions=len(strat),
        expected_sessions=len(expected),
        benchmark_reason=(
            "No benchmark supplied"
            if benchmark_returns is None
            else "Benchmark sessions differ"
            if bench is None
            else None
        ),
        category=period.category,
        start=period.start.strftime("%Y-%m-%d"),
        end=period.end.strftime("%Y-%m-%d"),
        trading_days=len(strat),
        strategy_return=strat_cum,
        strategy_vol=strat_vol,
        strategy_max_dd=_max_drawdown(strat),
        strategy_sharpe=_annualize_sharpe(strat, risk_free_rate),
        strategy_worst_day=float(strat.min()),
        strategy_best_day=float(strat.max()),
    )

    if bench is not None and len(bench) >= 2:
        bench_cum = float((1 + bench).to_numpy().prod()) - 1.0
        bench_vol = float(bench.std() * np.sqrt(252))
        result.benchmark_return = bench_cum
        result.benchmark_vol = bench_vol
        result.benchmark_max_dd = _max_drawdown(bench)
        result.excess_return = strat_cum - bench_cum

        # beta during crisis
        if bench.std() > 0:
            aligned = pd.DataFrame({"s": strat, "b": bench}).dropna()
            if len(aligned) >= 3:
                result.beta_during = float(aligned["s"].cov(aligned["b"]) / aligned["b"].var())

    return result


# ═══════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════


def compute_crisis_analysis(
    returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    config_path: str | Path | None = None,
    include_regimes: bool = False,
    *,
    risk_free_rate: float | None = None,
) -> dict[str, Any]:
    """Run full crisis/interesting-times analysis.

    Parameters
    ----------
    returns : pd.Series
        Daily strategy returns (non-cumulative, decimal).
    benchmark_returns : pd.Series, optional
        Daily benchmark returns. Compare only windows with matching sessions.
    config_path : str or Path, optional
        Custom JSON config path.  A path that does not exist raises
        ``FileNotFoundError``.
    include_regimes : bool
        Whether to include broader market regimes.

    Returns
    -------
    dict
        Keys:
        * ``summary``            – list of dicts for tabular output
        * ``details``            – dict[name → CrisisPeriodResult.to_dict()]
        * ``overlapping_count``  – int
        * ``total_defined``      – int
        * ``avg_crisis_return``  – float (mean strategy return across crises)
        * ``worst_crisis``       – str (name of worst crisis)
        * ``best_crisis``        – str (name of best crisis)
        * ``crisis_hit_rate``    – float (% of crises with positive return)
    """
    periods = load_crisis_periods(config_path, include_regimes=include_regimes)
    if not periods:
        return {
            "summary": [],
            "details": {},
            "overlapping_count": 0,
            "total_defined": 0,
            "avg_crisis_return": 0.0,
            "worst_crisis": "N/A",
            "best_crisis": "N/A",
            "crisis_hit_rate": 0.0,
        }

    results: list[CrisisPeriodResult] = []
    for p in periods:
        r = _analyze_period(p, returns, benchmark_returns, risk_free_rate)
        if r is not None:
            results.append(r)

    details: OrderedDict[str, dict[str, Any]] = OrderedDict()
    summary_rows: list[dict[str, Any]] = []
    for r in results:
        details[r.name] = r.to_dict()
        summary_rows.append(
            {
                "Period": r.name,
                "Dates": f"{r.start} → {r.end}",
                "Days": r.trading_days,
                "Return": r.strategy_return,
                "Vol (ann.)": r.strategy_vol,
                "Max DD": r.strategy_max_dd,
                "Sharpe": r.strategy_sharpe,
                "Worst Day": r.strategy_worst_day,
                "Benchmark": r.benchmark_return,
                "Excess": r.excess_return,
            }
        )

    complete = [r for r in results if r.coverage_sessions == r.expected_sessions]
    strat_returns = [r.strategy_return for r in complete]
    positive = [r for r in strat_returns if r > 0]

    return {
        "summary": summary_rows,
        "details": details,
        "overlapping_count": len(results),
        "total_defined": len(periods),
        "avg_crisis_return": float(np.mean(strat_returns)) if strat_returns else None,
        "worst_crisis": complete[int(np.argmin(strat_returns))].name if strat_returns else "N/A",
        "best_crisis": complete[int(np.argmax(strat_returns))].name if strat_returns else "N/A",
        "crisis_hit_rate": len(positive) / len(strat_returns) * 100 if strat_returns else 0.0,
    }
