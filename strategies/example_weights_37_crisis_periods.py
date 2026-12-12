# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 37 - What happened to the basket in each market crisis?

Mode: weights, long/cash. Universe: 50 US large caps, Oct 2016 - Oct 2026.
Idea: hold the equal-weight basket of the 50 stocks, and a defensive variant
that holds each stock only while its adjusted close is above its 200-session
average. Measure both in each crisis window of the bundled period table:
return, volatility, maximum drawdown, Sharpe ratio, worst day and beta.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_37_crisis_periods --data-file prices.csv
"""

import asyncio
import os
from pathlib import Path

import pandas as pd

from backtester import Backtester
from backtester.portfolio.crisis_analysis import compute_crisis_analysis, load_crisis_periods
from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

# Fix the rules and the period table before you look at any crisis.
TREND_SESSIONS, COST_BPS = 200, 5
INSTRUMENTS = (
    "A AAPL ABBV ABT ACGL ACN ADBE ADI ADM ADP ADSK AEE AEP AES AFL AIG AIZ AJG AKAM ALB "
    "ALGN ALL ALLE AMAT AMCR AMD AME AMGN AMP AMT AMZN ANET AON AOS APA APD APH APO APTV "
    "ARE ARES ATO AWK AXP AZO GOOGL LNT MMM MO T"
).split()
PERIOD = {"start": "2016-10-31", "end": "2026-10-30"}


class TrendBasket(Backtester):
    trend: int | None = None  # None means the equal-weight basket

    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("adj_close")
        if self.trend is None:
            return close.notna().astype(float)
        # Hold a stock only while its close is above its own trailing average.
        average = close.rolling(self.trend, min_periods=self.trend).mean()
        return close.gt(average).astype(float)

    def _compute_weights(self) -> pd.DataFrame:
        # Each stock keeps a fixed 1/50 slice; a stock below its average leaves its slice in cash.
        return self.signals / len(INSTRUMENTS)


def _local_prices() -> pd.DataFrame | None:
    data_file, legacy_file = os.getenv("QJ_DATA_FILE"), os.getenv("QJ_DATA_CSV")
    if data_file and legacy_file:
        raise ValueError("Choose only one local price file")
    path = data_file or legacy_file
    if not path:
        return None
    # Read the file once; both runs then use the same in-memory table.
    prices = pd.read_parquet(path) if Path(path).suffix == ".parquet" else pd.read_csv(path)
    dates = pd.to_datetime(prices["date"]).dt.strftime("%Y-%m-%d")
    keep = prices["symbol"].isin(INSTRUMENTS) & dates.between(PERIOD["start"], PERIOD["end"])
    return prices.loc[keep].reset_index(drop=True)


async def _run(prices: pd.DataFrame | None, trend: int | None) -> pd.Series:
    strategy = TrendBasket(
        source="local" if prices is not None else "sample",
        local_data=None if prices is None else prices.copy(),
        strategy_name="ExampleWeights37_CrisisPeriods",
        strategy_type="Crisis-period research check",
        instruments=INSTRUMENTS,
        backtest_period=PERIOD,
        initial_capital=100_000,
        weight_cost_model=FixedBpsWeightCostModel(total_bps=COST_BPS),
        skip_analysis=True,
        show_text_reports=False,
    )
    strategy.trend = trend
    await strategy.run_strategy()
    nav = strategy.portfolio_data.net_asset_value
    return nav / nav.shift(1, fill_value=strategy.initial_capital) - 1.0


def _sessions(returns: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(returns.index)
    naive = index.tz_localize(None) if index.tz is not None else index
    return index[(naive >= start) & (naive <= end)]


async def main() -> None:
    prices = _local_prices()
    basket = await _run(prices, None)
    trend = await _run(prices, TREND_SESSIONS)
    print(f"Return sessions: {len(basket)} ({basket.index[0].date()} to {basket.index[-1].date()})")

    # The basket alone, and the trend variant measured against the basket.
    alone = compute_crisis_analysis(basket)
    crises = compute_crisis_analysis(trend, benchmark_returns=basket)
    periods = load_crisis_periods()
    dropped = [p.name for p in periods if p.name not in crises["details"]]
    print(
        f"Crisis windows defined: {crises['total_defined']}, "
        f"covered by the data: {crises['overlapping_count']}"
    )
    print(f"Not covered, so not reported: {', '.join(dropped)}")

    if not crises["details"]:
        return

    rows = {}
    for name, row in crises["details"].items():
        base = alone["details"][name]
        rows[name] = {
            "days": row["trading_days"],
            "basket_ret": base["strategy_return"],
            "basket_dd": base["strategy_max_dd"],
            "basket_worst": base["strategy_worst_day"],
            "trend_ret": row["strategy_return"],
            "trend_dd": row["strategy_max_dd"],
            "trend_worst": row["strategy_worst_day"],
            "excess": row["excess_return"],
            "beta": row["beta_during"],
        }
    table = pd.DataFrame(rows).T
    percent = table.drop(columns=["days", "beta"]).astype(float).mul(100).round(2)
    print("Per window, in % (basket = equal weight; trend = 200-session filter):")
    days, beta = table["days"].astype(int), table["beta"].astype(float).round(2)
    print(pd.concat([days, percent, beta], axis=1).to_string())

    risk = pd.DataFrame(
        {
            name: {
                "basket_vol": alone["details"][name]["strategy_vol"] * 100,
                "trend_vol": row["strategy_vol"] * 100,
                "basket_sharpe": alone["details"][name]["strategy_sharpe"],
                "trend_sharpe": row["strategy_sharpe"],
            }
            for name, row in crises["details"].items()
        }
    ).T
    print("Annualized volatility (%) and Sharpe ratio inside each window:")
    print(risk.astype(float).round(2).to_string())

    for label, result in (("Basket", alone), ("Trend filter", crises)):
        print(
            f"{label}: average window return {result['avg_crisis_return']:.2%}, "
            f"worst {result['worst_crisis']}, best {result['best_crisis']}, "
            f"positive in {result['crisis_hit_rate']:.1f}% of covered windows"
        )

    # The broader regime windows: one of them starts before the first price.
    wide = compute_crisis_analysis(basket, include_regimes=True)
    print(
        f"With regimes: {wide['total_defined']} windows defined, "
        f"{wide['overlapping_count']} covered"
    )
    for period in load_crisis_periods(include_regimes=True):
        if period.category != "regime" or period.name not in wide["details"]:
            continue
        row = wide["details"][period.name]
        measured = _sessions(basket, period.start, period.end)
        print(
            f"  {period.name}: configured {row['start']} to {row['end']}, "
            f"measured {measured[0].date()} to {measured[-1].date()} "
            f"({row['trading_days']} sessions), basket return {row['strategy_return']:.2%}"
        )


if __name__ == "__main__":
    asyncio.run(main())
