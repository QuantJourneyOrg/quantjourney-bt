# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 28 - Randomized entry benchmark.

Mode: weights, long/cash. Universe: AAPL, 2020.
Idea: enter when the close crosses above its 20-session average and hold a 50%
target for five sessions. Replay the same exits, sizing and costs with random
entries, and rank the observed rule among the random replays.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_28_randomized_entries --data-file prices.csv
"""

import asyncio
import os
from pathlib import Path

import pandas as pd

from backtester import Backtester
from backtester.engines.random_entries import randomized_entry_benchmark
from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

# Fix these before you look at any result.
PROBABILITY, DRAWS, SEED = 0.1, 39, 2026
INSTRUMENTS = ["AAPL"]
PERIOD = {"start": "2020-01-02", "end": "2020-12-31"}


class FiveSessionHold(Backtester):
    entries: pd.DataFrame | None = None

    def _compute_signals(self) -> pd.DataFrame:
        if self.entries is not None:
            return self.entries.astype(float)
        # Probe run: record the observed crossovers and the eligible sessions.
        close = self.instruments_data.get_feature("adj_close")
        average = close.rolling(20).mean()
        self.eligible = average.notna()
        self.observed = (close > average) & (close.shift(1) <= average.shift(1))
        return self.observed.astype(float)

    def _compute_weights(self) -> pd.DataFrame:
        weights = self.signals.copy() * 0.0
        remaining = 0
        for row, signal in enumerate(self.signals.iloc[:, 0]):
            if remaining == 0 and signal:
                remaining = 5
            if remaining:
                weights.iloc[row, 0] = 0.5
                remaining -= 1
        return weights


def _local_prices() -> pd.DataFrame | None:
    data_file, legacy_file = os.getenv("QJ_DATA_FILE"), os.getenv("QJ_DATA_CSV")
    if data_file and legacy_file:
        raise ValueError("Choose only one local price file")
    path = data_file or legacy_file
    if not path:
        return None
    # Read the file once; every replay then uses the same in-memory table.
    prices = pd.read_parquet(path) if Path(path).suffix == ".parquet" else pd.read_csv(path)
    dates = pd.to_datetime(prices["date"]).dt.strftime("%Y-%m-%d")
    keep = prices["symbol"].isin(INSTRUMENTS) & dates.between(PERIOD["start"], PERIOD["end"])
    return prices.loc[keep].reset_index(drop=True)


async def main() -> None:
    prices = _local_prices()

    def build(entries: pd.DataFrame | None) -> FiveSessionHold:
        strategy = FiveSessionHold(
            source="local" if prices is not None else "sample",
            local_data=None if prices is None else prices.copy(),
            strategy_name="ExampleWeights28_RandomizedEntries",
            strategy_type="Entry-timing research check",
            instruments=INSTRUMENTS,
            backtest_period=PERIOD,
            initial_capital=100_000,
            weight_cost_model=FixedBpsWeightCostModel(total_bps=5),
            skip_analysis=True,
            show_text_reports=False,
        )
        strategy.entries = entries
        return strategy

    def replay(entries: pd.DataFrame) -> FiveSessionHold:
        strategy = build(entries)
        asyncio.run(strategy.run_strategy())
        return strategy

    probe = build(None)
    await probe.run_strategy()
    observed, eligible = probe.observed, probe.eligible
    runs = await asyncio.to_thread(
        randomized_entry_benchmark,
        observed,
        eligible,
        replay,
        probability=PROBABILITY,
        draws=DRAWS,
        seed=SEED,
    )
    random_runs = runs.iloc[1:]
    print(f"Eligible sessions: {int(eligible.to_numpy().sum())}")
    print("Observed rule:")
    print(runs.iloc[0].drop("observed").astype(float).round(4).to_string())
    print(f"Column medians across {DRAWS} random replays:")
    print(random_runs.drop(columns="observed").median().round(4).to_string())
    print(
        f"Random replays at or above the observed return: "
        f"{int((random_runs.net_return >= runs.net_return.iloc[0]).sum())} of {DRAWS}"
    )
    print(f"Upper-tail rank: {runs.attrs['upper_tail_rank']:.3f}")


if __name__ == "__main__":
    asyncio.run(main())
