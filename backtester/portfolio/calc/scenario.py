# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""
Scenario analysis: historical date windows and return shocks.

Each function works column by column on a T x N frame of per-period
returns and reports the compounded return of each column,
``prod(1 + r) - 1``. The functions know nothing about portfolio weights:
to stress a portfolio, pass its holdings' returns and combine the column
results with your weights, or pass the portfolio's own return column.

Read the shock semantics carefully:

- :func:`stress_test` adds the shock to EVERY period of the frame, so the
  shock compounds over the whole window. A shock of -0.05 on 21 daily
  rows is a 5% fall on each of the 21 days, not one 5% fall.
- :func:`stress_test_vectorized` with a Series shock does the same, by
  addition or by multiplication. With a DataFrame shock it applies a
  per-date shock path: a frame with one row shocks one date only.

pandas skips NaN when it compounds, so a missing return counts as a zero
return. A window with no rows in the frame returns 0.0.

Usage::

    from backtester.portfolio.calc.scenario import historical_scenario_analysis

    table = historical_scenario_analysis(returns, {"2022": ("2022-01-03", "2022-12-30")})
"""

from __future__ import annotations

import pandas as pd


def historical_scenario_analysis(
    returns: pd.DataFrame, scenarios: dict[str, tuple[str, str]]
) -> pd.DataFrame:
    """
    Compounded return of each column over each named date window.

    Args:
        returns: T x N frame of per-period returns with a date index.
        scenarios: name -> (start, end); both ends are inclusive
            (label-based ``returns.loc[start:end]``).

    Returns:
        N x S frame: rows are the return columns, columns are the
        scenario names. A window with no rows gives 0.0, and NaN returns
        inside a window count as zero.
    """
    out: dict[str, pd.Series] = {}
    for name, (start, end) in scenarios.items():
        window = returns.loc[start:end]
        out[name] = (1 + window).prod() - 1
    return pd.DataFrame(out)


def stress_test(returns: pd.DataFrame, shocks: dict[str, dict[str, float]]) -> pd.DataFrame:
    """
    Compounded return of each column after a constant per-period shock.

    Args:
        returns: T x N frame of per-period returns.
        shocks: scenario -> {column: shock}. The shock is ADDED to every
            row of that column, so it compounds over all T periods.
            Columns not in ``returns`` are ignored without a warning.

    Returns:
        N x S frame: rows are the return columns, columns are the scenario
        names. Unshocked columns keep their unshocked compounded return.
    """
    out: dict[str, pd.Series] = {}
    for scen, mapping in shocks.items():
        adj = returns.copy()
        for inst, shock in mapping.items():
            if inst in adj.columns:
                adj[inst] = adj[inst] + shock
        out[scen] = (1 + adj).prod() - 1
    return pd.DataFrame(out)


def stress_test_vectorized(
    returns: pd.DataFrame,
    scenarios: dict[str, pd.Series | pd.DataFrame],
    *,
    mode: str = "additive",
) -> pd.DataFrame:
    """
    Compounded return of each column after a constant or per-date shock.

    Args:
        returns: T x N frame of per-period returns.
        scenarios: scenario -> shock. A Series (indexed by column) is a
            constant shock applied to every period. A DataFrame is a shock
            path: it is aligned to ``returns`` by date and column, and
            missing dates or columns get a zero shock. A shock date that
            is not in ``returns.index`` (for example a time-zone-naive
            date against a UTC index) is dropped without a warning.
        mode: ``"additive"`` gives ``r + s``. Any other value gives the
            multiplicative form ``(1 + r)(1 + s) - 1``; the value is not
            validated.

    Returns:
        N x S frame: rows are the return columns, columns are the scenario
        names.

    Raises:
        TypeError: when a shock is neither a Series nor a DataFrame.
    """
    out: dict[str, pd.Series] = {}
    for name, shock in scenarios.items():
        adj = returns.copy()
        if isinstance(shock, pd.Series):
            s = shock.reindex(adj.columns).fillna(0.0)
            if mode == "additive":
                adj = adj.add(s, axis=1)
            else:
                # Compound the growth factors, as for a DataFrame shock: a zero
                # shock leaves the return unchanged.
                adj = (1.0 + adj).mul(1.0 + s, axis=1) - 1.0
        elif isinstance(shock, pd.DataFrame):
            path = shock.reindex(index=adj.index, columns=adj.columns).fillna(0.0)
            if mode == "additive":
                adj = adj + path
            else:
                adj = (1.0 + adj) * (1.0 + path) - 1.0
        else:
            raise TypeError("Shock must be a Series or DataFrame")
        out[name] = (1.0 + adj).prod() - 1.0
    return pd.DataFrame(out)
