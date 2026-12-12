# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Example Weights 36 - How did each trade behave between entry and exit?

Mode: weights sent as orders, long/cash. Universe: AAPL and ABBV, 2020.
Idea: run the 20-session trend rule through the order engine with fills at the
close. Match the fills into FIFO round trips, measure each round trip's best
and worst move after the entry fill (MFE and MAE), and compare the round trips
with the position episodes, from flat to flat. A second run trades only when
the target weights change.
Default: deterministic sample prices. Pass --data-file for real local prices.

Usage:
    ./strategy.sh example_weights_36_round_trips --data-file prices.csv
"""

import asyncio
import os
from pathlib import Path

import pandas as pd

from backtester import Backtester
from backtester.portfolio.calc.round_trips import RoundTripAnalyzer
from backtester.portfolio.rebalance import RebalancePolicy

# Fix the rule and the fill timing before you look at any result.
INSTRUMENTS = ["AAPL", "ABBV"]
PERIOD = {"start": "2020-01-02", "end": "2020-12-31"}
LOOKBACK, TARGET = 20, 0.25
FILL_AT = "close"  # the engine fills at the close; the analyzer must know it
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]


class OrderTrend(Backtester):
    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("close")
        return close.gt(close.rolling(LOOKBACK, min_periods=LOOKBACK).mean()).astype(float)

    def _compute_weights(self) -> pd.DataFrame:
        return self.signals * TARGET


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


async def _run(prices: pd.DataFrame | None, policy: RebalancePolicy | None) -> OrderTrend:
    strategy = OrderTrend(
        source="local" if prices is not None else "sample",
        local_data=None if prices is None else prices.copy(),
        strategy_name="ExampleWeights36_RoundTrips",
        strategy_type="Long / Cash research check",
        instruments=INSTRUMENTS,
        backtest_period=PERIOD,
        initial_capital=100_000,
        weight_execution="orders",
        fill_at=FILL_AT,
        rebalance_policy=policy,
        skip_analysis=True,
        show_text_reports=False,
    )
    await strategy.run_strategy()
    return strategy


def _analyzer(strategy: OrderTrend) -> RoundTripAnalyzer:
    trades = strategy.blotter.get_trades_dataframe()
    nav = strategy.portfolio_data.net_asset_value
    returns = nav / nav.shift(1, fill_value=strategy.initial_capital) - 1.0
    return RoundTripAnalyzer(
        trades,
        returns,
        strategy.initial_capital,
        prices=strategy.instruments_data.prices,
        fill_at=FILL_AT,
    )


def _with_episodes(round_trips: pd.DataFrame, episodes: pd.DataFrame) -> pd.DataFrame:
    """Tag each FIFO round trip with the position episode that opened its lot."""
    starts = episodes.reset_index(names="episode").sort_values("entry")
    tagged = pd.merge_asof(
        round_trips.reset_index(drop=True).sort_values("entry_time"),
        starts[["episode", "instrument", "entry", "exit"]],
        left_on="entry_time",
        right_on="entry",
        by="instrument",
    )
    # A round trip that ends on the episode's last sale closed the position;
    # any earlier sale was a trim back to the target weight.
    tagged["closed_by"] = (tagged["exit_time"] == tagged["exit"]).map(
        {True: "final sale", False: "trim"}
    )
    return tagged


def _episode_table(tagged: pd.DataFrame, episodes: pd.DataFrame) -> pd.DataFrame:
    per_episode = tagged.groupby("episode").agg(
        round_trips=("pnl_net", "size"), net_pnl=("pnl_net", "sum")
    )
    table = episodes.join(per_episode).fillna({"round_trips": 0, "net_pnl": 0.0})
    return table.astype({"round_trips": int})


async def main() -> None:
    prices = _local_prices()
    strategy = await _run(prices, None)
    analyzer = _analyzer(strategy)
    trades, rt = strategy.blotter.get_trades_dataframe(), analyzer.round_trips
    episodes = strategy.position_loss_duration()
    summary = analyzer.summary()

    print(f"Universe: {', '.join(INSTRUMENTS)}; {PERIOD['start']} to {PERIOD['end']}")
    print(f"Rule: close above its {LOOKBACK}-session average, {TARGET:.0%} target each")
    print(f"Orders filled at the {FILL_AT}; rebalanced to the target every session")
    print(f"Blotter trades: {len(trades)}")
    print(f"FIFO round trips: {len(rt)}; open lots at the end: {len(analyzer.open_lots)}")
    print(
        f"Position episodes (flat to flat): {len(episodes)}; "
        f"open at the end: {int(episodes['open_at_end'].sum())}"
    )

    print("Round-trip statistics:")
    print(f"  win rate             {summary['win_rate_trade']:.1%}")
    print(f"  profit factor        {summary['profit_factor_trade']:.2f}")
    print(f"  realized net P&L     {rt['pnl_net'].sum():,.2f}")
    print(f"  largest win / loss   {summary['largest_win']:,.2f} / {summary['largest_loss']:,.2f}")
    print(
        f"  holding days         mean {summary['avg_holding_days']:.1f}, "
        f"median {summary['median_holding_days']:.1f}, max {summary['max_holding_days']:.0f}"
    )
    print(f"  commission paid      {summary['total_commission']:,.2f}")

    print("Excursions and realized return, % of the entry price:")
    table = pd.DataFrame(
        {
            "MFE (best)": rt["mfe_pct"].quantile(QUANTILES),
            "return": rt["return_pct"].quantile(QUANTILES),
            "MAE (worst)": rt["mae_pct"].quantile(QUANTILES),
        }
    ).T.mul(100)
    table.columns = [f"p{round(q * 100)}" for q in QUANTILES]
    table["mean"] = [100 * rt[c].mean() for c in ("mfe_pct", "return_pct", "mae_pct")]
    print(table.round(2).to_string())
    print(
        f"Largest MFE: {summary['max_mfe_pct']:.2%}; worst MAE: {summary['worst_mae_pct']:.2%}; "
        f"round trips that were never above entry: {int((rt['mfe_pct'] <= 0).sum())}"
    )

    first = rt.iloc[0]
    print(
        f"First round trip: {first['instrument']} bought {first['entry_time'].date()} at "
        f"{first['entry_price']:.6f}, sold {first['exit_time'].date()} at "
        f"{first['exit_price']:.6f}; MFE {first['mfe_pct']:.2%}, MAE {first['mae_pct']:.2%}"
    )

    tagged = _with_episodes(rt, episodes)
    for closed_by, group in tagged.groupby("closed_by"):
        print(
            f"Round trips closed by a {closed_by}: {len(group)}, "
            f"win rate {(group['pnl_net'] > 0).mean():.1%}, "
            f"median quantity {group['quantity'].median():.0f}, "
            f"median MFE {group['mfe_pct'].median():.2%}"
        )
    per_episode = _episode_table(tagged, episodes)
    closed = per_episode.loc[~per_episode["open_at_end"]]
    print(
        f"Closed position episodes: {len(closed)}; with a realized gain: "
        f"{int((closed['net_pnl'] > 0).sum())} ({(closed['net_pnl'] > 0).mean():.1%})"
    )
    print(
        per_episode.assign(entry=per_episode["entry"].dt.date, exit=per_episode["exit"].dt.date)[
            ["instrument", "entry", "exit", "open_at_end", "round_trips", "net_pnl"]
        ]
        .round(2)
        .to_string(index=False)
    )

    # No calendar rebalance: trade only on a change of the target weights.
    policy = RebalancePolicy(frequency=None, rebalance_on_signal_change=True)
    on_change = await _run(prices, policy)
    other = _analyzer(on_change)
    other_rt, other_episodes = other.round_trips, on_change.position_loss_duration()
    other_closed = _episode_table(_with_episodes(other_rt, other_episodes), other_episodes)
    other_closed = other_closed.loc[~other_closed["open_at_end"]]
    print("Same rule, rebalanced only when the target weights change:")
    print(
        f"  blotter trades {len(on_change.blotter.get_trades_dataframe())}, "
        f"FIFO round trips {len(other_rt)}, open lots {len(other.open_lots)}, "
        f"round-trip win rate {(other_rt['pnl_net'] > 0).mean():.1%}"
    )
    print(
        f"  position episodes {len(other_episodes)}; closed episodes with a realized gain: "
        f"{int((other_closed['net_pnl'] > 0).sum())} of {len(other_closed)}"
    )
    print(
        f"  median MFE {other_rt['mfe_pct'].median():.2%}, "
        f"median MAE {other_rt['mae_pct'].median():.2%}"
    )


if __name__ == "__main__":
    asyncio.run(main())
