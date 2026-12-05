# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 29 - Paired test against an exposure-matched benchmark.

Mode: weights, long/cash. Universe: AAPL and ABBV, 2020.
Idea: run the 20-session trend rule with an assumed cash rate. Test whether its
mean daily return above the exposure-matched benchmark differs from zero, with
a stationary block bootstrap. Report the result for several block lengths.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_29_paired_inference --data-file prices.csv
"""

import asyncio
import math
import os

import pandas as pd

from backtester import Backtester
from backtester.walkforward.statistics.aggregation import paired_active_return_test

CASH_YIELD_ANNUAL = 0.0365  # Scenario rate.
SEED, DRAWS, CONFIDENCE = 2026, 1999, 0.95
BLOCK_SENSITIVITY = (5, 10, 30)  # Reported next to the default block length.


class CashTrend(Backtester):
    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("close")
        return close.gt(close.rolling(20, min_periods=20).mean()).astype(float)

    def _compute_weights(self) -> pd.DataFrame:
        return self.signals * 0.25


def _price_file() -> str | None:
    data_file, legacy_file = os.getenv("QJ_DATA_FILE"), os.getenv("QJ_DATA_CSV")
    if data_file and legacy_file:
        raise ValueError("Choose only one local price file")
    return data_file or legacy_file


async def main() -> None:
    price_file = _price_file()
    strategy = CashTrend(
        source="local" if price_file else "sample",
        local_data=price_file,
        strategy_name="ExampleWeights29_PairedInference",
        strategy_type="Long / Cash research check",
        instruments=["AAPL", "ABBV"],
        backtest_period={"start": "2020-01-02", "end": "2020-12-31"},
        initial_capital=100_000,
        cash_yield_annual=CASH_YIELD_ANNUAL,
        skip_analysis=True,
        show_text_reports=False,
    )
    await strategy.run_strategy()

    nav = strategy.portfolio_data.net_asset_value
    net = nav.div(nav.shift(1, fill_value=strategy.initial_capital)).sub(1)
    close = strategy.instruments_data.get_feature("close")
    market = close.pct_change(fill_method=None).mean(axis=1)
    market.iloc[0] = 0.0  # The run starts flat: the first session has no exposure.
    benchmark = strategy.exposure_adjusted_benchmark(market)["benchmark_return"]

    difference = net - benchmark
    print(f"Paired sessions: {len(difference)}")
    print(f"Annualized tracking error: {difference.std(ddof=1) * math.sqrt(252):.2%}")
    print("block   mean bp/day   lower bp/day   upper bp/day   p-value")
    default_block = round(math.sqrt(len(difference)))
    for block in (default_block, *BLOCK_SENSITIVITY):
        test = paired_active_return_test(
            net, benchmark, seed=SEED, draws=DRAWS, confidence=CONFIDENCE, mean_block=block
        )
        label = f"{block}*" if block == default_block else str(block)
        print(
            f"{label:>5}   {test['mean_active_return'] * 1e4:+11.3f}   "
            f"{test['lower'] * 1e4:+12.3f}   {test['upper'] * 1e4:+12.3f}   {test['p_value']:7.4f}"
        )
    print("* default: the rounded square root of the number of sessions")


if __name__ == "__main__":
    asyncio.run(main())
