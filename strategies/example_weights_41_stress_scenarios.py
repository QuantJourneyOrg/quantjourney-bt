# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 41 - What would a shock do to a momentum strategy's holdings?

Mode: weights, long/cash. Universe: 50 US large caps, Oct 2016 - Oct 2026.
Idea: run a 6-month momentum rule (top 10 stocks picked at month-end, equal
weights reset every session) and take
its holdings at the close of 30 September 2026. Replay four past stress
windows on those holdings and compare them with what the strategy and the
equal-weight basket actually did in each window. Then shock the holdings in
October 2026: once with a constant per-session shock, once with a one-day
shock path. Holdings are bought and held from the holdings date; they do not
trade after a shock, and cash earns zero.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_41_stress_scenarios --data-file prices.csv
"""

import asyncio
import os
from pathlib import Path

import pandas as pd

from backtester import Backtester
from backtester.portfolio.calc.scenario import (
    historical_scenario_analysis,
    stress_test,
    stress_test_vectorized,
)
from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

# Fix the strategy, the windows and the shocks before you look at any result.
LOOKBACK, SKIP, SIZE = 126, 21, 10
HOLDINGS_DATE = "2026-09-30"  # last month-end rebalance before the shock window
SHOCK_WINDOW = ("2026-10-01", "2026-10-30")
SHOCK = -0.10  # added to each holding's return
WINDOWS = {
    "Q4 2018 sell-off": ("2018-10-01", "2018-12-24"),
    "COVID-19 crash": ("2020-02-20", "2020-03-23"),
    "2022 rate shock": ("2022-01-04", "2022-10-12"),
    "2025 tariff shock": ("2025-02-20", "2025-04-08"),
}
INSTRUMENTS = (
    "A AAPL ABBV ABT ACGL ACN ADBE ADI ADM ADP ADSK AEE AEP AES AFL AIG AIZ AJG AKAM ALB "
    "ALGN ALL ALLE AMAT AMCR AMD AME AMGN AMP AMT AMZN ANET AON AOS APA APD APH APO APTV "
    "ARE ARES ATO AWK AXP AZO GOOGL LNT MMM MO T"
).split()
PERIOD = {"start": "2016-10-31", "end": "2026-10-30"}


class Momentum(Backtester):
    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("adj_close")
        past = close.shift(SKIP) / close.shift(SKIP + LOOKBACK) - 1.0
        picks = past.rank(axis=1, ascending=False, method="first").le(SIZE)
        picks = picks.astype(float).where(past.notna().all(axis=1), axis=0)
        month = pd.Series(close.index.month, index=close.index)
        month_end = month.ne(month.shift(-1))
        # Choose on the last session of each month and hold to the next choice.
        return picks.where(month_end, axis=0).ffill().fillna(0.0)

    def _compute_weights(self) -> pd.DataFrame:
        return self.signals / SIZE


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


async def run(prices: pd.DataFrame | None) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """Strategy daily returns, holdings at HOLDINGS_DATE, and daily stock returns."""
    strategy = Momentum(
        source="local" if prices is not None else "sample",
        local_data=prices,
        strategy_name="ExampleWeights41_StressScenarios",
        strategy_type="Stress scenario research check",
        instruments=INSTRUMENTS,
        backtest_period=PERIOD,
        initial_capital=100_000,
        weight_cost_model=FixedBpsWeightCostModel(total_bps=5),
        skip_analysis=True,
        show_text_reports=False,
    )
    await strategy.run_strategy()
    nav = strategy.portfolio_data.net_asset_value
    returns = nav / nav.shift(1, fill_value=strategy.initial_capital) - 1.0
    closing = strategy.portfolio_data.exposure_weights.loc[HOLDINGS_DATE]
    if isinstance(closing, pd.DataFrame):
        closing = closing.iloc[-1]
    holdings = closing[closing > 0].sort_values(ascending=False)
    close = strategy.instruments_data.get_feature("adj_close")
    return returns, holdings, close.pct_change(fill_method=None)


def portfolio(per_stock: pd.DataFrame, holdings: pd.Series) -> pd.Series:
    """Buy-and-hold portfolio return: weights at the start times each stock's compounded return."""
    return per_stock.loc[holdings.index].mul(holdings, axis=0).sum()


async def main() -> None:
    returns, holdings, stocks = await run(_local_prices())
    print(f"Holdings at the close of {HOLDINGS_DATE} ({len(holdings)} stocks):")
    print(holdings.round(4).to_string())
    print(f"Invested {holdings.sum():.2%}; the rest is cash at zero return")

    frame = stocks[holdings.index].copy()
    frame["strategy_actual"] = returns
    frame["basket_actual"] = stocks.mean(axis=1)
    history = historical_scenario_analysis(frame, WINDOWS)
    replay = pd.DataFrame(
        {
            "sessions": {n: len(frame.loc[a:b]) for n, (a, b) in WINDOWS.items()},
            "holdings_replay": portfolio(history, holdings),
            "strategy_actual": history.loc["strategy_actual"],
            "basket_actual": history.loc["basket_actual"],
        }
    )
    print(
        f"Historical windows, compounded return (holdings_replay = the {HOLDINGS_DATE} "
        "holdings, bought and held from the window start):"
    )
    print(replay.round(4).to_string())
    print("Each holding in each window:")
    print(history.loc[holdings.index].round(4).to_string())

    window = stocks.loc[SHOCK_WINDOW[0] : SHOCK_WINDOW[1], holdings.index]
    constant = {sym: SHOCK for sym in holdings.index}
    one_day = pd.DataFrame(SHOCK, index=window.index[:1], columns=holdings.index)
    tables = {
        "none": historical_scenario_analysis(window, {"x": SHOCK_WINDOW})["x"],
        "const_loop": stress_test(window, {"x": constant})["x"],
        "const_add": stress_test_vectorized(window, {"x": pd.Series(constant)})["x"],
        "const_mult": stress_test_vectorized(
            window, {"x": pd.Series(constant)}, mode="multiplicative"
        )["x"],
        "1day_add": stress_test_vectorized(window, {"x": one_day})["x"],
        "1day_mult": stress_test_vectorized(window, {"x": one_day}, mode="multiplicative")["x"],
    }
    per_stock = pd.DataFrame(tables)
    if per_stock["1day_add"].equals(per_stock["none"]):
        raise RuntimeError("the one-day shock date is not in the return index")
    book = pd.DataFrame({"portfolio": portfolio(per_stock, holdings)})
    book["change_vs_none"] = book["portfolio"] - book.loc["none", "portfolio"]
    print(
        f"Shock {SHOCK:+.0%} on every holding, {len(window)} sessions "
        f"({window.index[0].date()} to {window.index[-1].date()}); "
        f"one-day shock on {window.index[0].date()}:"
    )
    print("const_* = shock in every session (stress_test loop, Series additive, Series")
    print("multiplicative); 1day_* = one-row DataFrame shock path (additive, multiplicative)")
    print(book.round(4).to_string())
    print("Per holding, compounded return over the window:")
    print(per_stock.round(4).to_string())


if __name__ == "__main__":
    asyncio.run(main())
