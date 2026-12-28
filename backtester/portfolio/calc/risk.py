"""
Risk calculations for QuantJourney portfolio reports.

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.portfolio.config import resolve_risk_free_rate


def compute_drawdowns(returns: pd.DataFrame) -> pd.DataFrame:
    nav = (1 + returns).cumprod()
    # Initial wealth is a peak even when the first return is negative.
    peak = nav.cummax().clip(lower=1.0)
    return (nav - peak) / peak


def compute_max_drawdown(returns: pd.DataFrame) -> pd.Series:
    return compute_drawdowns(returns).min()


def sharpe_ratio(
    returns: pd.DataFrame,
    *,
    risk_free_rate: float | None = None,
    days_per_year: int = 252,
    annualize: bool = True,
) -> pd.Series:
    rf_daily = resolve_risk_free_rate(risk_free_rate) / float(days_per_year)
    # Repeated nonzero values can have a tiny sample deviation after rounding.
    sd = returns.std()
    valid = (returns.max() > returns.min()) & (sd > 0) & np.isfinite(sd)
    ratio = (returns.mean() - rf_daily) / sd.where(valid)
    if annualize:
        ratio = ratio * np.sqrt(days_per_year)
    return ratio


def sample_sharpe(returns: np.ndarray, rate_per_period: float, periods: int = 1) -> float:
    """Sharpe for one complete sample. Preserve a genuine zero excess return."""
    if len(returns) < 2 or not np.isfinite(returns).all() or np.ptp(returns) == 0:
        return float("nan")
    sd = returns.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        return float("nan")
    return float((returns.mean() - rate_per_period) / sd * np.sqrt(periods))


def historical_es(returns: np.ndarray, confidence: float = 0.95) -> float:
    """Signed expected shortfall. Split fractional mass at the empirical threshold."""
    if not 0 < confidence < 1:
        raise ValueError("Confidence must lie strictly between zero and one")
    values = np.sort(np.asarray(returns, dtype=float))
    if not len(values) or not np.isfinite(values).all():
        return np.nan
    mass = len(values) * (1 - confidence)
    k = int(mass)
    return (
        float((values[:k].sum() + (mass - k) * values[k]) / mass)
        if k < len(values)
        else float(values.mean())
    )
