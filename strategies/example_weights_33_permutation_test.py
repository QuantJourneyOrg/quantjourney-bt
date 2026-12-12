# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 33 - Would the momentum rules do as well on scrambled prices?

Mode: weights, long/cash. Universe: 50 US large caps, Oct 2016 - Oct 2026.
Idea: W32 tested 20 cross-sectional momentum variants against the equal-weight
basket. This example asks a Monte Carlo permutation test (MCPT) whether the
result needs the real order of the prices. It scores the best W32 variant
against two nulls: its weight path shifted in time, and the same rule on
scrambled prices (each market rebuilt from its daily returns in a random
order). Then it repeats the whole 20-variant search on each scrambled market,
so that the test counts the choice of the best variant. The score is the
per-session Sharpe ratio of the return above the equal-weight basket, after
5 basis points of cost on traded weight.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_33_permutation_test --data-file prices.csv
"""

import asyncio
import os
from pathlib import Path

import numpy as np
import pandas as pd

from backtester import Backtester
from backtester.portfolio.weight_cost import FixedBpsWeightCostModel
from backtester.validation import MCPTConfig, MCPTResult, MCPTRunner

# Fix the family, the tested variant and the test before you look at any result.
LOOKBACKS, SIZES, SKIP = [21, 63, 126, 189, 252], [5, 10, 15, 20], 21
CHOSEN = (63, 5)  # the best of the 20 variants in W32
PERMUTATIONS, SEED, COST_BPS = 999, 2026, 5.0
INSTRUMENTS = (
    "A AAPL ABBV ABT ACGL ACN ADBE ADI ADM ADP ADSK AEE AEP AES AFL AIG AIZ AJG AKAM ALB "
    "ALGN ALL ALLE AMAT AMCR AMD AME AMGN AMP AMT AMZN ANET AON AOS APA APD APH APO APTV "
    "ARE ARES ATO AWK AXP AZO GOOGL LNT MMM MO T"
).split()
PERIOD = {"start": "2016-10-31", "end": "2026-10-30"}


def momentum_weights(
    close: pd.DataFrame, lookback: int, sizes: list[int]
) -> dict[int, pd.DataFrame]:
    """Long-only target weights for one lookback and each portfolio size.

    The function reads only the frame it receives, so the same rule can run on
    real and on scrambled prices.
    """
    # Return from L+21 sessions ago to 21 sessions ago: skip the latest month.
    past = close.shift(SKIP) / close.shift(SKIP + lookback) - 1.0
    rank = past.rank(axis=1, ascending=False, method="first")
    # All variants start on the same date: the first month end with the longest lookback.
    ready = close.shift(SKIP + max(LOOKBACKS)).notna().all(axis=1)
    month = pd.Series(close.index.month, index=close.index)
    choose = ready & month.ne(month.shift(-1))
    # Choose on the last session of each month and hold to the next choice.
    return {
        size: rank.le(size).astype(float).where(choose, axis=0).ffill().fillna(0.0) / size
        for size in sizes
    }


def above_basket(weights: pd.DataFrame) -> pd.DataFrame:
    """Subtract the equal-weight basket on invested sessions: the test scores active return."""
    basket = weights.gt(0).any(axis=1).astype(float) / weights.shape[1]
    return weights.sub(basket, axis=0)


def chosen_weights(close: pd.DataFrame) -> pd.DataFrame:
    lookback, size = CHOSEN
    return above_basket(momentum_weights(close, lookback, [size])[size])


def sharpe_above_basket(returns: np.ndarray, weights: pd.DataFrame) -> float:
    """Score one weight path as MCPTRunner does: held weights, linear cost, Sharpe."""
    target = weights.to_numpy()
    held = np.vstack([np.zeros(target.shape[1]), target[:-1]])
    traded = np.abs(np.diff(target, axis=0, prepend=0.0)).sum(axis=1)
    daily = (held * returns).sum(axis=1) - traded * COST_BPS * 1e-4
    return float(daily.mean() / daily.std(ddof=1))


def search_scores(close: pd.DataFrame) -> pd.Series:
    """The whole W32 search: score all 20 variants on one market."""
    returns = close.pct_change().fillna(0.0).to_numpy()
    scores = {
        f"L{lookback}_N{size}": sharpe_above_basket(returns, above_basket(weights))
        for lookback in LOOKBACKS
        for size, weights in momentum_weights(close, lookback, SIZES).items()
    }
    return pd.Series(scores).sort_values(ascending=False)


def best_variant(close: pd.DataFrame) -> float:
    return float(search_scores(close).iloc[0])


class Momentum(Backtester):
    """The chosen variant, long-only. The engine run loads and checks the prices."""

    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("adj_close")
        lookback, size = CHOSEN
        return momentum_weights(close, lookback, [size])[size]

    def _compute_weights(self) -> pd.DataFrame:
        return self.signals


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


async def load_close() -> pd.DataFrame:
    """Run the chosen variant once in the engine and return its price panel."""
    prices = _local_prices()
    strategy = Momentum(
        source="local" if prices is not None else "sample",
        local_data=prices,
        strategy_name="ExampleWeights33_PermutationTest",
        strategy_type="Monte Carlo permutation test",
        instruments=INSTRUMENTS,
        backtest_period=PERIOD,
        initial_capital=100_000,
        weight_cost_model=FixedBpsWeightCostModel(total_bps=COST_BPS),
        skip_analysis=True,
        show_text_reports=False,
    )
    await strategy.run_strategy()
    return strategy.instruments_data.get_feature("adj_close")[INSTRUMENTS]


def _row(label: str, result: MCPTResult) -> str:
    q = result.null_quantiles()
    ann = np.sqrt(result.periods_per_year)
    return (
        f"{label:<30}{result.observed * ann:>9.3f}{q['q50'] * ann:>9.3f}"
        f"{q['q95'] * ann:>9.3f}{result.p_value:>9.3f}"
    )


async def main() -> None:
    close = await load_close()
    name = f"L{CHOSEN[0]}_N{CHOSEN[1]}"
    weights = chosen_weights(close)
    held = weights.shift(1, fill_value=0.0).abs().sum(axis=1).gt(0)
    print(f"Sessions: {len(close)} ({close.index[0].date()} to {close.index[-1].date()})")
    print(f"Sessions with active return: {int(held.sum())} (from {held.idxmax().date()})")

    def config(mode: str) -> MCPTConfig:
        # One seed and one count: run_bars and run_training draw the same scrambled markets.
        return MCPTConfig(mode=mode, n_permutations=PERMUTATIONS, cost_bps=COST_BPS, seed=SEED)

    timing = MCPTRunner(config("signal_timing")).run(weights, close.pct_change())
    bars = MCPTRunner(config("bar_permutation")).run_bars(close, chosen_weights)
    search = MCPTRunner(config("training_process")).run_training(close, best_variant)

    scores = search_scores(close)
    print(f"Best of {len(scores)} variants on the input prices: {scores.index[0]}")
    print("Top three, annualized Sharpe ratio above the basket:")
    print((scores.head(3) * np.sqrt(252)).round(3).to_string())
    print(f"Permutations: {PERMUTATIONS}, seed: {SEED}, cost: {COST_BPS:g} bp")
    print("Annualized Sharpe ratio above the basket: observed, null median, null 95th percentile")
    print(f"{'test':<30}{'observed':>9}{'median':>9}{'95th':>9}{'p':>9}")
    print(_row(f"{name}, shifted weights", timing))
    print(_row(f"{name}, scrambled prices", bars))
    print(_row("best of 20, scrambled prices", search))
    # Same markets in both nulls: the search can only match or beat the single variant.
    other = int((search.null_distribution > bars.null_distribution + 1e-12).sum())
    print(f"Scrambled markets where another variant beat {name}: {other} of {PERMUTATIONS}")
    print(f"Verdict for the search: {search.verdict}")


if __name__ == "__main__":
    asyncio.run(main())
