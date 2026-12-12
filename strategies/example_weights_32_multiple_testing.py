# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 32 - Which momentum variants beat the basket after a family correction?

Mode: weights, long/cash. Universe: 50 US large caps, Oct 2016 - Oct 2026.
Idea: test 20 cross-sectional momentum variants (5 lookbacks x 4 portfolio
sizes) against the equal-weight basket of the same stocks. Each variant picks
its stocks at month-end; the default daily policy trades the picks on the next
session and resets them to equal weights every session.
Each variant is one candidate. The Romano-Wolf stepdown corrects the p-values
for the size of the family and for the correlation between the variants.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_32_multiple_testing --data-file prices.csv
"""

import asyncio
import itertools
import os
from pathlib import Path

import numpy as np
import pandas as pd

from backtester import Backtester
from backtester.portfolio.weight_cost import FixedBpsWeightCostModel
from backtester.validation import romano_wolf_stepdown

# Fix the family and the test before you look at any result.
LOOKBACKS, SIZES, SKIP = [21, 63, 126, 189, 252], [5, 10, 15, 20], 21
RESAMPLES, SEED = 1999, 2026
INSTRUMENTS = (
    "A AAPL ABBV ABT ACGL ACN ADBE ADI ADM ADP ADSK AEE AEP AES AFL AIG AIZ AJG AKAM ALB "
    "ALGN ALL ALLE AMAT AMCR AMD AME AMGN AMP AMT AMZN ANET AON AOS APA APD APH APO APTV "
    "ARE ARES ATO AWK AXP AZO GOOGL LNT MMM MO T"
).split()
PERIOD = {"start": "2016-10-31", "end": "2026-10-30"}


class Momentum(Backtester):
    lookback: int | None = None  # None means the equal-weight basket
    size: int = len(INSTRUMENTS)

    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("adj_close")
        if self.lookback is None:
            return close.notna().astype(float)
        # Return from L+21 sessions ago to 21 sessions ago: skip the latest month.
        past = close.shift(SKIP) / close.shift(SKIP + self.lookback) - 1.0
        picks = past.rank(axis=1, ascending=False, method="first").le(self.size)
        picks = picks.astype(float).where(past.notna().all(axis=1), axis=0)
        month = pd.Series(close.index.month, index=close.index)
        month_end = month.ne(month.shift(-1))
        # Choose on the last session of each month and hold to the next choice.
        return picks.where(month_end, axis=0).ffill().fillna(0.0)

    def _compute_weights(self) -> pd.DataFrame:
        return self.signals / self.size


def _local_prices() -> pd.DataFrame | None:
    data_file, legacy_file = os.getenv("QJ_DATA_FILE"), os.getenv("QJ_DATA_CSV")
    if data_file and legacy_file:
        raise ValueError("Choose only one local price file")
    path = data_file or legacy_file
    if not path:
        return None
    # Read the file once; every candidate then uses the same in-memory table.
    prices = pd.read_parquet(path) if Path(path).suffix == ".parquet" else pd.read_csv(path)
    dates = pd.to_datetime(prices["date"]).dt.strftime("%Y-%m-%d")
    keep = prices["symbol"].isin(INSTRUMENTS) & dates.between(PERIOD["start"], PERIOD["end"])
    return prices.loc[keep].reset_index(drop=True)


async def _run(
    prices: pd.DataFrame | None, lookback: int | None, size: int
) -> tuple[pd.Series, pd.Timestamp]:
    strategy = Momentum(
        source="local" if prices is not None else "sample",
        local_data=None if prices is None else prices.copy(),
        strategy_name="ExampleWeights32_MultipleTesting",
        strategy_type="Strategy-family research check",
        instruments=INSTRUMENTS,
        backtest_period=PERIOD,
        initial_capital=100_000,
        weight_cost_model=FixedBpsWeightCostModel(total_bps=5),
        skip_analysis=True,
        show_text_reports=False,
    )
    strategy.lookback, strategy.size = lookback, size
    await strategy.run_strategy()
    nav = strategy.portfolio_data.net_asset_value
    invested = strategy.portfolio_data.exposure_weights.abs().sum(axis=1) > 0
    returns = nav / nav.shift(1, fill_value=strategy.initial_capital) - 1.0
    return returns, invested.idxmax()


async def main() -> None:
    prices = _local_prices()
    basket, _ = await _run(prices, None, len(INSTRUMENTS))
    runs = {
        f"L{lookback}_N{size}": await _run(prices, lookback, size)
        for lookback, size in itertools.product(LOOKBACKS, SIZES)
    }
    # Test only the sessions on which every variant was invested.
    start = max(first for _, first in runs.values())
    rules = pd.DataFrame({name: returns for name, (returns, _) in runs.items()})
    active = rules.loc[start:].sub(basket.loc[start:], axis=0).iloc[1:]
    print(f"Candidates: {active.shape[1]} momentum variants against the equal-weight basket")
    print(f"Test sessions: {len(active)} ({active.index[0].date()} to {active.index[-1].date()})")

    # The "sharpe" statistic of an active return is its information ratio. Scaling each
    # variant by its own volatility stops the most volatile one dominating the maximum.
    table = romano_wolf_stepdown(active, statistic="sharpe", n_resamples=RESAMPLES, seed=SEED)
    table["active_ann_pct"] = active.mean() * 252 * 100
    table["info_ratio"] = table["statistic_annualized"]
    table["p_bonferroni"] = np.minimum(1.0, table["p_naive"] * len(table))
    table["corr_with_best"] = active.corrwith(active[table.index[0]])
    columns = ["rank", "active_ann_pct", "info_ratio", "p_naive", "p_bonferroni", "p_adjusted"]
    print(table[columns + ["corr_with_best"]].round(4).to_string())

    for level in (0.05, 0.10):
        print(
            f"Variants with p < {level:.2f}: naive {int((table.p_naive < level).sum())}, "
            f"Bonferroni {int((table.p_bonferroni < level).sum())}, "
            f"Romano-Wolf {int((table.p_adjusted < level).sum())}"
        )
    upper = np.triu(np.ones((len(table), len(table)), dtype=bool), k=1)
    median_corr = np.median(active.corr().to_numpy()[upper])
    basket_total = (1 + basket.loc[active.index]).prod() - 1
    print(f"Median pairwise correlation of active returns: {median_corr:.3f}")
    print(f"Basket total return over the test sessions: {basket_total:.2%}")


if __name__ == "__main__":
    asyncio.run(main())
