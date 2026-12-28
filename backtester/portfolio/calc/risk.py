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
    excess = returns - rf_daily
    sd = excess.std()
    ratio = excess.mean() / sd.where(sd > 0)
    if annualize:
        ratio = ratio * np.sqrt(days_per_year)
    return ratio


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
