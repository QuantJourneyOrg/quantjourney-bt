# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""
Liquidity analytics: Amihud illiquidity, average daily range, zero-return days.

Each function takes daily series for one instrument and returns one number:

    from backtester.portfolio.calc.liquidity import compute_liquidity_summary

    returns = adj_close.pct_change(fill_method=None)  # gaps stay NaN
    summary = compute_liquidity_summary(
        returns=returns,
        volume_proxy=close * volume,  # daily dollar volume
        high=high,
        low=low,
        nav=close,  # divide the high-low range by the close of the same stock
    )

The functions do not scale or annualize. The Amihud value is per unit of
``volume_proxy``: with dollar volume it is the absolute return per dollar
traded.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def amihud_illiquidity(returns: pd.Series, volume_proxy: pd.Series) -> float:
    """Mean of ``abs(return) / volume_proxy`` over the dates of both series.

    The series are inner-joined on their index. Zero volume and infinite
    ratios are dropped from the mean. Empty or missing input gives NaN.
    """
    if returns is None or volume_proxy is None or len(returns) == 0:
        return float("nan")
    r, v = returns.align(volume_proxy, join="inner")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (r.abs() / v.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    return float(ratio.mean()) if len(ratio) else float("nan")


def average_daily_range(
    high: pd.Series | None, low: pd.Series | None, nav: pd.Series | None
) -> float | None:
    """Mean of ``(high - low) / nav`` over the dates of all three series.

    The result is a range ratio only when ``nav`` is on the same scale as
    ``high`` and ``low``, for example the close of the same instrument. A
    zero ``nav`` is dropped from the mean. A missing input, or no date shared
    by ``high`` and ``low``, gives ``None``; no date shared with ``nav`` gives
    NaN.
    """
    if high is None or low is None or nav is None:
        return None
    h, low_aligned = high.align(low, join="inner")
    h, n = h.align(nav, join="inner")
    rng = (h - low_aligned).replace([np.inf, -np.inf], np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        adr = (rng / n.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    return float(adr.mean()) if len(adr) else None


def zero_return_days_ratio(returns: pd.Series) -> float:
    """Share of non-missing returns that are exactly zero."""
    if returns is None or len(returns) == 0:
        return float("nan")
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    return float((r == 0).sum() / len(r))


def compute_liquidity_summary(
    *,
    returns: pd.Series,
    volume_proxy: pd.Series,
    high: pd.Series | None = None,
    low: pd.Series | None = None,
    nav: pd.Series | None = None,
) -> dict[str, Any]:
    """The three measures above in one dict.

    Keys: ``amihud_illiquidity``, ``avg_daily_range`` (``None`` unless high,
    low and nav are given) and ``zero_return_days``.
    """
    return {
        "amihud_illiquidity": amihud_illiquidity(returns, volume_proxy),
        "avg_daily_range": average_daily_range(high, low, nav),
        "zero_return_days": zero_return_days_ratio(returns),
    }
