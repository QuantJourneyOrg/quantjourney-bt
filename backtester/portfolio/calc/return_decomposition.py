# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Daily equity return attribution against a fixed market allocation."""

import numpy as np
import pandas as pd

from backtester.portfolio.accounting.cash_yield import validate_cash_book


def decompose_equity_returns(
    opening_weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    opening_betas: pd.DataFrame,
    market: pd.Series,
    cash: pd.Series,
    net: pd.Series,
    cost_return: pd.Series,
    *,
    reference_exposure: float,
) -> pd.DataFrame:
    """Compare actual sizing with equal sizing across the same opening holdings."""
    if not 0 <= reference_exposure <= 1:
        raise ValueError("reference_exposure must be fixed in [0, 1]")
    validate_cash_book(opening_weights)
    dates, symbols = opening_weights.index, opening_weights.columns
    if not dates.is_unique or not dates.is_monotonic_increasing or not symbols.is_unique:
        raise ValueError("weights require unique ordered sessions and distinct symbols")
    inputs = (asset_returns, opening_betas, market, cash, net, cost_return)
    if any(not obj.index.equals(dates) for obj in inputs):
        raise ValueError("all attribution inputs must use the same sessions")
    if any(not frame.columns.equals(symbols) for frame in (asset_returns, opening_betas)):
        raise ValueError("returns and betas must match the opening instruments")
    if (
        not all(np.isfinite(s).all() for s in (market, cash, net, cost_return))
        or (cost_return < 0).any()
    ):
        raise ValueError("returns and costs must be finite and costs nonnegative")
    held = opening_weights > 0
    exposure = opening_weights.sum(axis=1)
    equal = held.mul(exposure.div(held.sum(axis=1).clip(lower=1)), axis=0)
    active_assets = asset_returns.sub(cash, axis=0).where(held, 0.0)
    betas = opening_betas.where(held, 0.0)
    if not np.isfinite(active_assets.to_numpy()).all() or not np.isfinite(betas.to_numpy()).all():
        raise ValueError("each held position requires a valid return and a prior beta estimate")
    market_premium = market - cash
    specific = active_assets - betas.mul(market_premium, axis=0)
    result = pd.DataFrame(index=dates)
    result["cash"] = cash
    result["market"] = reference_exposure * market_premium
    result["timing"] = (exposure - reference_exposure) * market_premium
    result["selection_beta"] = ((equal * betas).sum(axis=1) - exposure) * market_premium
    result["selection_specific"] = (equal * specific).sum(axis=1)
    result["sizing_beta"] = ((opening_weights - equal) * betas).sum(axis=1) * market_premium
    result["sizing_specific"] = ((opening_weights - equal) * specific).sum(axis=1)
    result["costs"] = -cost_return
    result["residual"] = net - result.sum(axis=1)
    return result
