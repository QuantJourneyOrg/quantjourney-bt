# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 31 - Time spent holding losing positions.

Mode: weights sent as orders, long/cash. Universe: AAPL and ABBV, 2020.
Idea: run the 20-session trend rule through the order engine with fills at the
close. For each uninterrupted position, count the sessions whose close was
below the remaining position's average entry cost.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_31_position_loss_duration --data-file prices.csv
"""

import asyncio
import os

import pandas as pd

from backtester import Backtester


class OrderTrend(Backtester):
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
    strategy = OrderTrend(
        source="local" if price_file else "sample",
        local_data=price_file,
        strategy_name="ExampleWeights31_PositionLossDuration",
        strategy_type="Long / Cash research check",
        instruments=["AAPL", "ABBV"],
        backtest_period={"start": "2020-01-02", "end": "2020-12-31"},
        initial_capital=100_000,
        weight_execution="orders",
        fill_at="close",
        skip_analysis=True,
        show_text_reports=False,
    )
    await strategy.run_strategy()

    episodes = strategy.position_loss_duration()
    fills = strategy.fill_engine.fill_history
    print(
        f"{len(fills)} fills, {len(episodes)} position episodes, "
        f"{int(episodes['open_at_end'].sum())} open at the end"
    )
    with_losses = int((episodes["loss_sessions"] > 0).sum())
    print(f"Episodes with at least one session below cost: {with_losses}")
    print(f"Median observed sessions per episode: {episodes['observed_sessions'].median():.1f}")
    summary = episodes.groupby("instrument").agg(
        episodes=("entry", "size"),
        observed_sessions=("observed_sessions", "sum"),
        loss_sessions=("loss_sessions", "sum"),
        longest_loss_streak=("longest_loss_streak", "max"),
    )
    print(summary.to_string())
    worst = episodes.sort_values(["loss_sessions", "longest_loss_streak"], ascending=False).head(5)
    columns = [
        "instrument",
        "direction",
        "entry",
        "exit",
        "observed_sessions",
        "loss_sessions",
        "longest_loss_streak",
    ]
    print(
        worst.assign(entry=worst["entry"].dt.date, exit=worst["exit"].dt.date)[columns].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
