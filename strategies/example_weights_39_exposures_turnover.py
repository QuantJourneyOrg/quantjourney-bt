# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 39 - How much did a long/short book hold and trade?

Mode: weights, dollar-neutral long/short. Universe: 50 US large caps, Oct 2016 - Oct 2026.
Idea: each month, buy the 10 stocks with the best 126-session momentum (the
latest 21 sessions skipped) and short the 10 worst. Each stock has a 5% target,
which the default 5% cash buffer scales to 4.75% of the account value.
After the run, take the share quantities (units) and prices of the run and
measure long and short exposure, traded value as a share of the account value,
and the traded shares as a share of each stock's daily volume.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_39_exposures_turnover --data-file prices.csv
"""

import asyncio
import os
from pathlib import Path

import pandas as pd

from backtester import Backtester
from backtester.portfolio.calc.exposures import (
    compute_exposures,
    compute_short_long_exposure,
    compute_turnover,
    volume_participation,
)
from backtester.portfolio.rebalance import RebalancePolicy
from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

# Fix the rule, the account size and the noise threshold before you look at any result.
LOOKBACK, SKIP, N_SIDE, SIDE_WEIGHT = 126, 21, 10, 0.5
CAPITAL, COST_BPS = 10_000_000, 5
MIN_TRADE_VALUE = 1.0  # dollars; smaller unit changes are floating-point noise
INSTRUMENTS = (
    "A AAPL ABBV ABT ACGL ACN ADBE ADI ADM ADP ADSK AEE AEP AES AFL AIG AIZ AJG AKAM ALB "
    "ALGN ALL ALLE AMAT AMCR AMD AME AMGN AMP AMT AMZN ANET AON AOS APA APD APH APO APTV "
    "ARE ARES ATO AWK AXP AZO GOOGL LNT MMM MO T"
).split()
PERIOD = {"start": "2016-10-31", "end": "2026-10-30"}


class LongShortMomentum(Backtester):
    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("adj_close")
        past = close.shift(SKIP) / close.shift(SKIP + LOOKBACK) - 1.0
        best = past.rank(axis=1, ascending=False, method="first").le(N_SIDE)
        worst = past.rank(axis=1, ascending=True, method="first").le(N_SIDE)
        side = (best.astype(float) - worst.astype(float)).where(past.notna().all(axis=1), axis=0)
        month = pd.Series(close.index.month, index=close.index)
        # Choose on the last session of each month and hold to the next choice.
        return side.where(month.ne(month.shift(-1)), axis=0).ffill().fillna(0.0)

    def _compute_weights(self) -> pd.DataFrame:
        return self.signals * (SIDE_WEIGHT / N_SIDE)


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


async def _run(prices: pd.DataFrame | None) -> LongShortMomentum:
    strategy = LongShortMomentum(
        cash_buffer=0.05,
        allow_leverage=True,
        source="local" if prices is not None else "sample",
        local_data=prices,
        strategy_name="ExampleWeights39_ExposuresTurnover",
        strategy_type="Long / Short research check",
        instruments=INSTRUMENTS,
        backtest_period=PERIOD,
        initial_capital=CAPITAL,
        max_position_size=1.0,
        # Trade only when the target changes: the session after each monthly choice.
        rebalance_policy=RebalancePolicy(frequency=None, rebalance_on_signal_change=True),
        weight_cost_model=FixedBpsWeightCostModel(total_bps=COST_BPS),
        skip_analysis=True,
        show_text_reports=False,
    )
    await strategy.run_strategy()
    return strategy


async def main() -> None:
    strategy = await _run(_local_prices())
    units = strategy.portfolio_data.positions  # signed share quantities
    nav = strategy.portfolio_data.net_asset_value
    price = strategy.instruments_data.get_feature("adj_close")  # the price the weights use
    volume = strategy.instruments_data.get_feature("volume")
    if not (price.index.equals(units.index) and volume.index.equals(units.index)):
        raise ValueError("prices, volume and units must share one calendar")

    values = compute_exposures(price, units)
    gap = (values - strategy.portfolio_data.exposure_values).abs().max().max()
    held = units.abs().sum(axis=1) > 0
    first = held.idxmax()
    invested = held.loc[first:].index
    print(
        f"Long top {N_SIDE} / short bottom {N_SIDE} by {LOOKBACK}-session momentum, monthly, "
        f"${CAPITAL:,.0f}, {COST_BPS} bp cost"
    )
    print(
        f"Sessions: {len(units)} ({units.index[0].date()} to {units.index[-1].date()}); "
        f"invested from {first.date()} ({len(invested)} sessions)"
    )
    print(f"Units x price against the engine's exposure values: max gap ${gap:.2f}")

    book = compute_short_long_exposure(price, units).div(nav, axis=0).loc[invested] * 100
    book["Gross"], book["Net"] = book["Long"] - book["Short"], book["Long"] + book["Short"]
    print("Exposure as % of account value over the invested sessions:")
    print(book.describe().loc[["mean", "min", "50%", "max"]].round(2).to_string())

    traded = compute_turnover(units, INSTRUMENTS, add_total=True, prices=price)
    flag = compute_turnover(units, INSTRUMENTS)  # no prices: 0/1 "position changed"
    trades = traded[INSTRUMENTS] > MIN_TRADE_VALUE
    days = trades.any(axis=1)
    years = len(invested) / 252
    per_year = traded["Total"].sum() / years / nav.loc[invested].mean()
    share = traded["Total"] / nav * 100
    print(f"Sessions with trades above ${MIN_TRADE_VALUE:.0f}: {int(days.sum())}")
    print(f"Traded value (buys + sells) per year: {per_year:.2f} x the average account value")
    print(
        f"Traded value on a trading session, % of account value: median "
        f"{share[days].median():.1f}, max {share.max():.1f} ({share.idxmax().date()})"
    )
    print(
        f"Stock-sessions flagged 'changed' without prices: {int(flag.sum().sum())}; "
        f"with traded value above ${MIN_TRADE_VALUE:.0f}: {int(trades.sum().sum())}"
    )

    # Units and volume are both counted in the shares of the price file.
    rate = volume_participation(units.diff().abs(), volume)[trades].stack() * 100
    no_volume = int((trades & volume.eq(0)).sum().sum())
    print(
        f"Participation of daily volume per trade, %: median {rate.median():.3f}, "
        f"95th percentile {rate.quantile(0.95):.3f}, max {rate.max():.1f}"
    )
    print(f"Trades on zero-volume sessions (participation NaN): {no_volume}")
    top = rate.nlargest(5).rename("participation_pct").to_frame()
    top["traded_value"] = [traded.at[day, symbol] for day, symbol in top.index]
    top["volume"] = [volume.at[day, symbol] for day, symbol in top.index]
    top.index = [f"{symbol} {day.date()}" for day, symbol in top.index]
    print("Largest participation per trade:")
    print(top.round(2).to_string())


if __name__ == "__main__":
    asyncio.run(main())
