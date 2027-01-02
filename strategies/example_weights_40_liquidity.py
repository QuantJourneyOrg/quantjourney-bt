# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 40 - How liquid were the holdings of a long/short book?

Mode: weights, dollar-neutral long/short. Universe: 50 US large caps, Oct 2016 - Oct 2026.
Idea: run the monthly long/short momentum book of W39 (10 long and 10 short,
4.75% of the account value each after the cash buffer). Measure each stock's
Amihud illiquidity (absolute daily return per dollar traded), average daily
range and share of zero-return days. Then weight each year's Amihud values by
the book's average long and short holdings in that year, and compare them with
the equal-weight average of the universe. These are descriptive, after-the-run
numbers, not trading signals.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_40_liquidity --data-file prices.csv
"""

import asyncio
import os
from pathlib import Path

import pandas as pd

from backtester import Backtester
from backtester.portfolio.calc.liquidity import amihud_illiquidity, compute_liquidity_summary
from backtester.portfolio.rebalance import RebalancePolicy
from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

# Fix the rule, the units and the data screen before you look at any result.
LOOKBACK, SKIP, N_SIDE, SIDE_WEIGHT = 126, 21, 10, 0.5
CAPITAL, COST_BPS = 10_000_000, 5
BP_PER_100M = 1e4 * 1e8  # absolute return per dollar -> basis points per $100 million
MIN_DAYS = 200  # a stock-year needs more than 200 sessions with a return and volume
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
        strategy_name="ExampleWeights40_Liquidity",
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


def _weighted(amihud: pd.Series, weight: pd.Series) -> float:
    """Holdings-weighted mean over the stocks that have a value."""
    weight = weight[amihud.notna() & weight.gt(0)]
    return float((amihud[weight.index] * weight).sum() / weight.sum())


async def main() -> None:
    strategy = await _run(_local_prices())
    feature = strategy.instruments_data.get_feature
    close, high, low, volume = feature("close"), feature("high"), feature("low"), feature("volume")
    returns = feature("adj_close").pct_change(fill_method=None)
    dollar_volume = close * volume  # Amihud's denominator: the day's traded dollar value

    rows = {
        symbol: compute_liquidity_summary(
            returns=returns[symbol],
            volume_proxy=dollar_volume[symbol],
            high=high[symbol],
            low=low[symbol],
            nav=close[symbol],  # the range is divided by the close of the same stock
        )
        for symbol in INSTRUMENTS
    }
    table = pd.DataFrame(rows).T.astype(float)
    table["amihud_bp_per_100m"] = table["amihud_illiquidity"] * BP_PER_100M
    table["range_pct"] = table["avg_daily_range"] * 100
    table["zero_return_pct"] = table["zero_return_days"] * 100
    table = table.sort_values("amihud_bp_per_100m")
    columns = ["amihud_bp_per_100m", "range_pct", "zero_return_pct"]
    print(f"Per stock, {close.index[0].date()} to {close.index[-1].date()}, sorted by Amihud:")
    print(pd.concat([table[columns].head(5), table[columns].tail(5)]).round(2).to_string())
    print(f"Median Amihud: {table['amihud_bp_per_100m'].median():.2f} bp per $100 million")
    print(
        f"Zero-volume sessions per stock: max {int(volume.eq(0).sum().max())} "
        f"({volume.eq(0).sum().idxmax()})"
    )

    # Amihud (2002) admits a stock-year only with data on more than 200 days.
    weights = strategy.portfolio_data.exposure_weights
    book = weights.abs().sum(axis=1) > 0
    year = returns.index.year
    valid_day = returns.notna() & volume.gt(0)
    records, dropped_held = [], []
    for y in sorted(set(year)):
        days = year == y
        sessions = valid_day[days].sum()
        values = {
            s: amihud_illiquidity(returns.loc[days, s], dollar_volume.loc[days, s])
            for s in INSTRUMENTS
            if sessions[s] > MIN_DAYS
        }
        amihud = pd.Series(values, index=INSTRUMENTS, dtype=float) * BP_PER_100M
        held = weights.loc[days & book.to_numpy()]
        if amihud.notna().sum() == 0 or held.empty:
            continue
        long, short = held.clip(lower=0).mean(), (-held).clip(lower=0).mean()
        dropped_held += [
            f"{s} {y}" for s in INSTRUMENTS if amihud.isna()[s] and long[s] + short[s] > 0
        ]
        records.append(
            {
                "year": y,
                "stocks": int(amihud.notna().sum()),
                "long_book": _weighted(amihud, long),
                "short_book": _weighted(amihud, short),
                "universe_mean": float(amihud.mean()),
                "universe_median": float(amihud.median()),
            }
        )
    if not records:
        print(f"No year has a held stock with more than {MIN_DAYS} valid days.")
        return
    by_year = pd.DataFrame(records).set_index("year")
    print(f"Holdings-weighted Amihud by year, bp per $100 million (stock-years > {MIN_DAYS} days):")
    print(by_year.round(2).to_string())
    print(f"Held stock-years without a valid value: {', '.join(dropped_held) or 'none'}")
    mean = by_year.mean()
    print(
        f"Average over {len(by_year)} years: long book {mean['long_book']:.2f}, "
        f"short book {mean['short_book']:.2f}, universe mean {mean['universe_mean']:.2f}, "
        f"universe median {mean['universe_median']:.2f}"
    )


if __name__ == "__main__":
    asyncio.run(main())
