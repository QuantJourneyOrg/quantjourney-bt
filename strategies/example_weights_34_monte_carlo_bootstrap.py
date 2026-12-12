# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 34 - How bad could the path of a trend-filtered basket have been?

Mode: weights, long/cash. Universe: 50 US large caps, Oct 2016 - Oct 2026.
Idea: on the last session of each month, hold each stock whose adjusted close
is above its 200-session average, at 1/50 of the account; keep the rest in
cash. Then resample the strategy's daily returns with a block bootstrap and
compare the one historical path with 2,000 resampled paths, at three block
lengths.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_34_monte_carlo_bootstrap --data-file prices.csv
"""

import asyncio
import os
from pathlib import Path

import numpy as np
import pandas as pd

from backtester import Backtester
from backtester.portfolio.calc.montecarlo import MonteCarloSimulation
from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

# Fix the strategy, the simulation and the thresholds before you look at any result.
TREND, N_SIMS, BLOCKS, SEED = 200, 2000, (5, 21, 63), 2026
BUST_LEVEL = -0.30
INSTRUMENTS = (
    "A AAPL ABBV ABT ACGL ACN ADBE ADI ADM ADP ADSK AEE AEP AES AFL AIG AIZ AJG AKAM ALB "
    "ALGN ALL ALLE AMAT AMCR AMD AME AMGN AMP AMT AMZN ANET AON AOS APA APD APH APO APTV "
    "ARE ARES ATO AWK AXP AZO GOOGL LNT MMM MO T"
).split()
PERIOD = {"start": "2016-10-31", "end": "2026-10-30"}


class TrendBasket(Backtester):
    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("adj_close")
        above = close.gt(close.rolling(TREND, min_periods=TREND).mean()).astype(float)
        month = pd.Series(close.index.month, index=close.index)
        month_end = month.ne(month.shift(-1))
        # Decide on the last session of each month and hold to the next decision.
        return above.where(month_end, axis=0).ffill().fillna(0.0)

    def _compute_weights(self) -> pd.DataFrame:
        return self.signals / len(INSTRUMENTS)


def _local_prices() -> pd.DataFrame | None:
    data_file, legacy_file = os.getenv("QJ_DATA_FILE"), os.getenv("QJ_DATA_CSV")
    if data_file and legacy_file:
        raise ValueError("Choose only one local price file")
    path = data_file or legacy_file
    if not path:
        return None
    prices = pd.read_parquet(path) if Path(path).suffix == ".parquet" else pd.read_csv(path)
    dates = pd.to_datetime(prices["date"]).dt.strftime("%Y-%m-%d")
    keep = prices["symbol"].isin(INSTRUMENTS) & dates.between(PERIOD["start"], PERIOD["end"])
    return prices.loc[keep].reset_index(drop=True)


async def strategy_returns(prices: pd.DataFrame | None) -> pd.Series:
    """Daily net returns of the strategy, from its first invested session."""
    strategy = TrendBasket(
        source="local" if prices is not None else "sample",
        local_data=prices,
        strategy_name="ExampleWeights34_MonteCarloBootstrap",
        strategy_type="Path-risk research check",
        instruments=INSTRUMENTS,
        backtest_period=PERIOD,
        initial_capital=100_000,
        weight_cost_model=FixedBpsWeightCostModel(total_bps=5),
        skip_analysis=True,
        show_text_reports=False,
    )
    await strategy.run_strategy()
    nav = strategy.portfolio_data.net_asset_value
    invested = strategy.portfolio_data.exposure_weights.abs().sum(axis=1) > 0
    returns = nav / nav.shift(1, fill_value=strategy.initial_capital) - 1.0
    # Before the first decision the account holds only cash: that is not the rule.
    return returns.loc[invested.idxmax() :]


def history(returns: pd.Series) -> dict[str, float]:
    """The one historical path, measured like each simulated path."""
    nav = np.concatenate([[1.0], np.cumprod(1.0 + returns.to_numpy())])
    drawdown = nav / np.maximum.accumulate(nav) - 1.0
    return {
        "total_return": float(nav[-1] - 1.0),
        "cagr": float(nav[-1] ** (252 / len(returns)) - 1.0),
        "max_drawdown": float(drawdown.min()),
    }


def simulate(returns: pd.Series, block: int, past: dict[str, float]) -> dict[str, float]:
    mc = MonteCarloSimulation(returns, n_sims=N_SIMS, block_size=block, seed=SEED).run()
    s = mc.summary
    return {
        "median_total_return": s["median_total_return"],
        "total_return_5pct (VaR 95%)": mc.var_at_horizon(confidence=0.95),
        "total_return_95pct": float(s["nav_95pct"] / mc.initial_nav - 1.0),
        "median_cagr": s["median_cagr"],
        "median_max_dd": s["median_max_dd"],
        "max_dd_5pct (deep tail)": s["dd_5pct"],
        "worst_max_dd": s["worst_dd"],
        # Long blocks can copy the historical fall exactly; a threshold just below it keeps
        # those copies from being counted by rounding in the last digits.
        "P(max_dd < historical)": mc.bust_probability(threshold=past["max_drawdown"] - 1e-9),
        f"P(max_dd <= {BUST_LEVEL:.0%})": mc.bust_probability(threshold=BUST_LEVEL),
        "P(total >= historical)": mc.goal_probability(target=past["total_return"]),
        "P(total >= 0)": mc.goal_probability(target=0.0),
    }


async def main() -> None:
    returns = await strategy_returns(_local_prices())
    past = history(returns)
    print(
        f"Strategy sessions: {len(returns)} "
        f"({returns.index[0].date()} to {returns.index[-1].date()})"
    )
    print(
        f"Historical path: total return {past['total_return']:.2%}, "
        f"CAGR {past['cagr']:.2%}, max drawdown {past['max_drawdown']:.2%}"
    )
    print(f"Bootstrap: {N_SIMS} paths of {len(returns)} sessions each, seed {SEED}")
    table = pd.DataFrame({f"block {b}": simulate(returns, b, past) for b in BLOCKS})
    print(table.round(4).to_string())


if __name__ == "__main__":
    asyncio.run(main())
