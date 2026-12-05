# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Monte Carlo benchmark for a strategy with replaceable entry decisions."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from backtester.core import Backtester


def _measure(strategy: "Backtester", sessions: pd.Index) -> dict[str, float]:
    portfolio = strategy.portfolio_data
    if portfolio is None or not isinstance(portfolio.net_asset_value, pd.Series):
        raise ValueError("the replay callback must return a completed strategy")
    nav = portfolio.net_asset_value
    exposure = portfolio.exposure_weights
    if not isinstance(exposure, pd.DataFrame) or not exposure.index.equals(sessions):
        raise ValueError("replay exposure must match all supplied sessions")
    if not nav.index.equals(sessions) or not np.isfinite(nav).all() or (nav <= 0).any():
        raise ValueError("the replay must return positive NAV on all supplied sessions")
    opening_nav = nav.shift(1, fill_value=strategy.initial_capital)
    if strategy.execution_mode == "weights" and strategy.weight_execution == "fast":
        breakdown = strategy._weight_cost_breakdown
        if breakdown is None:
            raise ValueError("the replay must include the executed weight ledger")
        values = breakdown.trade_values.abs().sum(axis=1)
    else:
        if strategy.fill_engine is None:
            raise ValueError("the replay must include the executed fill ledger")
        notionals = np.zeros(len(sessions))
        for fill in strategy.fill_engine.fill_history:
            pos = sessions.get_indexer(pd.Index([fill.timestamp]))[0]
            if pos < 0:
                raise ValueError("executed fill outside the replay sessions")
            notionals[pos] += strategy._trade_notional(
                instrument=fill.instrument, quantity=fill.quantity, price=fill.fill_price
            )
        values = pd.Series(notionals, index=sessions)
    return {
        "net_return": float(nav.iloc[-1] / strategy.initial_capital - 1),
        "turnover": float((values.abs() / opening_nav).sum()),
        "mean_gross_exposure": float(exposure.abs().sum(axis=1).mean()),
    }


def randomized_entry_benchmark(
    observed: pd.DataFrame,
    eligible: pd.DataFrame,
    replay: Callable[[pd.DataFrame], "Backtester"],
    *,
    probability: float,
    draws: int,
    seed: int,
) -> pd.DataFrame:
    """Replay observed entries and independent Bernoulli draws on eligible instrument dates."""
    if not 0 < probability < 1 or draws < 1:
        raise ValueError("require 0 < probability < 1 and at least one draw")
    if (
        eligible.empty
        or not isinstance(eligible.index, pd.DatetimeIndex)
        or not eligible.index.is_monotonic_increasing
        or not eligible.index.is_unique
        or not eligible.columns.is_unique
        or not eligible.index.equals(observed.index)
        or not eligible.columns.equals(observed.columns)
    ):
        raise ValueError("entry masks must share ordered unique sessions and instruments")
    for mask in (observed, eligible):
        if not all(pd.api.types.is_bool_dtype(t) for t in mask.dtypes) or mask.isna().any().any():
            raise ValueError("entry masks must contain boolean values without gaps")
    if (observed & ~eligible).any().any() or not eligible.any().any():
        raise ValueError("provide eligible opportunities for every observed entry")
    rng = np.random.default_rng(seed)

    def score(mask: pd.DataFrame) -> dict[str, float]:
        row = _measure(replay(mask.copy()), mask.index)
        row["entry_signals"] = int(mask.to_numpy().sum())
        return row

    rows = [score(observed)]
    for _ in range(draws):
        random_mask = eligible & (rng.random(eligible.shape) < probability)
        rows.append(score(random_mask))
    result = pd.DataFrame(rows, index=pd.Index(range(draws + 1), name="run"))
    result["observed"] = result.index == 0
    exceedances = int((result.net_return.iloc[1:] >= result.net_return.iloc[0]).sum())
    result.attrs.update(
        seed=seed,
        draws=draws,
        probability=probability,
        upper_tail_rank=(1 + exceedances) / (draws + 1),
    )
    return result
