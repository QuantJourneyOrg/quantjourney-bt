# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 38 - Which factors explain a momentum strategy's return?

Mode: weights, long/cash. Universe: 50 US large caps, Oct 2016 - Oct 2026.
Idea: run a 6-month momentum rule (top 10 stocks picked at month-end, equal
weights reset every session). Build
three factor return series from the same 50 stocks, with fixed rules and
signals known at the prior close: market (equal-weight basket), momentum
(12-1 month winners minus losers) and low volatility (calm minus volatile
stocks). Regress the strategy's daily returns on them by OLS and split the
return into alpha, factor contributions and a residual, year by year.
The factors are constructed, in-sample factors from this universe, not
published factor data. An equal-weight basket run is a control: its market
beta must be close to its invested fraction.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_38_factor_attribution --data-file prices.csv
"""

import asyncio
import os
from pathlib import Path

import pandas as pd

from backtester import Backtester
from backtester.portfolio.calc.attribution import (
    compute_factor_attribution,
    compute_factor_exposures_ols,
    compute_performance_attribution,
)
from backtester.portfolio.weight_cost import FixedBpsWeightCostModel

# Fix the strategy and the factor rules before you look at any result.
LOOKBACK, SKIP, SIZE = 126, 21, 10  # strategy: 6-1 month momentum, top 10
MOM_LOOKBACK, VOL_WINDOW, LEG = 252, 63, 10  # factors: 12-1 momentum, 63-session volatility
INSTRUMENTS = (
    "A AAPL ABBV ABT ACGL ACN ADBE ADI ADM ADP ADSK AEE AEP AES AFL AIG AIZ AJG AKAM ALB "
    "ALGN ALL ALLE AMAT AMCR AMD AME AMGN AMP AMT AMZN ANET AON AOS APA APD APH APO APTV "
    "ARE ARES ATO AWK AXP AZO GOOGL LNT MMM MO T"
).split()
PERIOD = {"start": "2016-10-31", "end": "2026-10-30"}
FACTORS = ["MKT", "MOM", "LOWVOL"]


def _month_end(index: pd.DatetimeIndex) -> pd.Series:
    month = pd.Series(index.month, index=index)
    return month.ne(month.shift(-1))


class Momentum(Backtester):
    lookback: int | None = None  # None means the equal-weight basket control

    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("adj_close")
        if self.lookback is None:
            return close.notna().astype(float)
        past = close.shift(SKIP) / close.shift(SKIP + self.lookback) - 1.0
        picks = past.rank(axis=1, ascending=False, method="first").le(SIZE)
        picks = picks.astype(float).where(past.notna().all(axis=1), axis=0)
        # Choose on the last session of each month and hold to the next choice.
        return picks.where(_month_end(close.index), axis=0).ffill().fillna(0.0)

    def _compute_weights(self) -> pd.DataFrame:
        if self.lookback is None:
            return self.signals / len(INSTRUMENTS)
        return self.signals / SIZE


def _long_short(score: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Top LEG minus bottom LEG by score, chosen at each month end, held from the next session."""
    rank = score.rank(axis=1, ascending=False, method="first")
    weights = rank.le(LEG).astype(float) - rank.gt(score.shape[1] - LEG).astype(float)
    weights = (weights / LEG).where(score.notna().all(axis=1), axis=0)
    weights = weights.where(_month_end(score.index), axis=0).ffill()
    # Weights known at the prior close earn the next session's return.
    return (weights.shift(1) * returns).sum(axis=1, min_count=1)


def build_factors(close: pd.DataFrame) -> pd.DataFrame:
    """Constructed, in-sample factor returns from the same stocks; gross of costs."""
    returns = close.pct_change(fill_method=None)
    momentum_score = close.shift(SKIP) / close.shift(SKIP + MOM_LOOKBACK) - 1.0
    calm_score = -returns.rolling(VOL_WINDOW).std()  # high score = low volatility
    return pd.DataFrame(
        {
            "MKT": returns.mean(axis=1),
            "MOM": _long_short(momentum_score, returns),
            "LOWVOL": _long_short(calm_score, returns),
        }
    )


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


async def run(
    prices: pd.DataFrame | None, lookback: int | None
) -> tuple[pd.Series, pd.Timestamp, pd.DataFrame]:
    strategy = Momentum(
        source="local" if prices is not None else "sample",
        local_data=None if prices is None else prices.copy(),
        strategy_name="ExampleWeights38_FactorAttribution",
        strategy_type="Factor attribution research check",
        instruments=INSTRUMENTS,
        backtest_period=PERIOD,
        initial_capital=100_000,
        weight_cost_model=FixedBpsWeightCostModel(total_bps=5),
        skip_analysis=True,
        show_text_reports=False,
    )
    strategy.lookback = lookback
    await strategy.run_strategy()
    nav = strategy.portfolio_data.net_asset_value
    invested = strategy.portfolio_data.exposure_weights.abs().sum(axis=1) > 0
    returns = nav / nav.shift(1, fill_value=strategy.initial_capital) - 1.0
    return returns, invested.idxmax(), strategy.instruments_data.get_feature("adj_close")


async def regression_inputs(prices: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strategy and control returns, and the factors, on the sessions where all are live."""
    momentum, first_trade, close = await run(prices, LOOKBACK)
    basket, basket_first, _ = await run(prices, None)
    factors = build_factors(close)
    strategies = pd.DataFrame({"momentum_top10": momentum, "basket_control": basket})
    data = strategies.join(factors, how="inner").dropna()
    data = data.loc[data.index > max(first_trade, basket_first)]
    return data[strategies.columns], data[FACTORS]


def contributions(returns: pd.Series, factors: pd.DataFrame, coefs: pd.Series) -> pd.DataFrame:
    """Daily alpha, one column per factor, residual, and their Total."""
    exposures = coefs.to_frame().T
    parts = pd.DataFrame(index=returns.index)
    parts["alpha"] = coefs["alpha"]
    for name in FACTORS:  # one factor at a time gives one line per factor
        parts[name] = compute_factor_attribution(factors[[name]], exposures).iloc[:, 0]
    parts["residual"] = returns - parts.sum(axis=1)
    return compute_performance_attribution(parts)


async def main() -> None:
    prices = _local_prices()
    returns, factors = await regression_inputs(prices)
    print(
        "Factors: constructed in-sample from the same 50 stocks (MKT = equal-weight basket, "
        f"MOM = 12-1 month top {LEG} minus bottom {LEG}, LOWVOL = calm {LEG} minus volatile {LEG})"
    )
    print(
        f"Regression sessions: {len(returns)} "
        f"({returns.index[0].date()} to {returns.index[-1].date()})"
    )
    print("Factor mean return, % a year (x 252):")
    print((factors.mean() * 252 * 100).round(2).to_string())
    print("Factor correlations:")
    print(factors.corr().round(2).to_string())

    coefs = compute_factor_exposures_ols(returns, factors)
    fitted = compute_factor_attribution(factors, coefs).add(coefs["alpha"], axis=1)
    table = coefs.copy()
    table.insert(1, "alpha_ann_pct", coefs["alpha"] * 252 * 100)
    table["r_squared"] = 1.0 - (returns - fitted).var() / returns.var()  # computed here
    print("OLS point estimates (alpha per day; alpha_ann_pct = alpha x 252 x 100):")
    print(table.round(6).to_string())

    parts = contributions(returns["momentum_top10"], factors, coefs.loc["momentum_top10"])
    # With an intercept, OLS residuals sum to zero: the parts then add up to the return sum.
    print(f"Sum of the daily residuals: {parts['residual'].sum():.2e}")
    print("Contributions, sum of daily returns in percentage points:")
    by_year = parts.groupby(parts.index.year).sum() * 100
    by_year.loc["all"] = parts.sum() * 100
    print(by_year.round(2).to_string())
    total = (1 + returns["momentum_top10"]).prod() - 1
    print(f"Compounded strategy return over the sessions: {total:.2%}")


if __name__ == "__main__":
    asyncio.run(main())
