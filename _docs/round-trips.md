Tags: backtester, research-toolkit, trade-analytics, excursions
Created: 2026-12-05
Updated: 2026-12-30
ADRs: ADR-431 (related execution correctness constraints)
Repos: quantjourney-bt

# FIFO round trips with trade excursions (MAE and MFE)

The 0.20.0 source distribution includes this guide.
`RoundTripAnalyzer` matches the fills of a blotter into first-in, first-out (FIFO) round trips.
It reports the profit, cost, holding time and price excursions of each round trip, and summary statistics for the run.
It lives in `backtester/portfolio/calc/round_trips.py`.

## What it answers

A fill is one executed trade in the blotter. A round trip is one matched quantity: the quantity that one fill opened and a later fill closed.
The maximum favorable excursion (MFE) is the best price after the entry fill, as a return on the entry price.
The maximum adverse excursion (MAE) is the worst price after the entry fill, as a return on the entry price.

Use the analyzer to see how each piece of a position behaved between its entry and its exit, and to study stop and exit levels.
Use it after a run on the order engine, or on a weight strategy with `weight_execution="orders"`.

Do not read a round trip as a trading decision. A rebalancing rule splits one buy into many round trips.
For one row per position, from flat to flat, use `strategy.position_loss_duration()`.

## Module boundaries

| Name | Responsibility |
|---|---|
| `RoundTripAnalyzer` | Matches the fills, attaches the excursions and computes all statistics. |
| `RoundTripAnalyzer.round_trips` | Property: one row per completed round trip. |
| `RoundTripAnalyzer.open_lots` | Property: the quantity that is still open after the last fill. |
| `RoundTripAnalyzer.summary()` | One flat dictionary with all run statistics. |
| `RoundTripAnalyzer.summary_by_direction()` | Round-trip statistics for `"all"`, `"long"` and `"short"`. |
| `RoundTripAnalyzer.instrument_summary()` | Round-trip statistics, one row per instrument. |
| `holding_periods_list()`, `pnl_series()`, `pnl_with_timestamps()` | Plot inputs: holding days, net profit, and net profit by exit time. |
| `RoundTrip`, `OpenLot` | Frozen records of one round trip and one open lot. |

## Use it

```python
from backtester.portfolio.calc.round_trips import RoundTripAnalyzer

trades = strategy.blotter.get_trades_dataframe()
nav = strategy.portfolio_data.net_asset_value
returns = nav / nav.shift(1, fill_value=strategy.initial_capital) - 1.0
analyzer = RoundTripAnalyzer(
    trades,
    returns,
    initial_capital=strategy.initial_capital,
    prices=strategy.instruments_data.prices,
    fill_at=strategy.fill_engine.fill_at,
)
rt = analyzer.round_trips
stats = analyzer.summary()
```

## How it works

1. Sort the trades by timestamp with a stable sort. Trades with the same timestamp keep their input order.
2. For each instrument, keep a queue of open lots with a signed quantity: positive for long, negative for short.
   A buy has a positive sign and a sell a negative sign.
3. A trade with the opposite sign closes the oldest lot first, then the next lot. Each match is one round trip.
   A trade that crosses zero closes the old lots and opens a new lot with the rest.
   Quantities within `1e-9` of each other count as equal.
4. Split each commission (`TransactionCost`) in proportion to the matched quantity.
5. Select the bars between the two fills from the fill timing `fill_at`.
   A fill at the close comes after its bar's high and low, so the entry bar is left out and the exit bar is kept.
   A fill at the open comes before them, so the entry bar is kept and the exit bar is left out.
6. Build the price path from the entry fill price, the exit fill price, and the highs and lows of the selected bars.

```text
q = matched quantity; s = +1 long, -1 short; p_in, p_out = fill prices
pnl_gross  = s * q * (p_out - p_in)
pnl_net    = pnl_gross - c_in * q / Q_in - c_out * q / Q_out    (c = fill commission, Q = fill quantity)
return_pct = pnl_net / (q * p_in)
H_close = bars t with t_in <  t <= t_out        H_open = bars t with t_in <= t < t_out
long:  mfe_pct = max(p_in, p_out, max high over H) / p_in - 1
       mae_pct = min(p_in, p_out, min low over H) / p_in - 1
short: mfe_pct = 1 - min(p_in, p_out, min low over H) / p_in
       mae_pct = 1 - max(p_in, p_out, max high over H) / p_in
```

Because the fill prices are part of the path, `mae_pct <= s * (p_out - p_in) / p_in <= mfe_pct`, also for fills outside their bar's range.

## Inputs and contracts

- `trades_df`: columns `Timestamp`, `Instrument`, `Side`, `Quantity` (unsigned) and `Price` (fill price, slippage included).
  `TransactionCost` and `TradeValue` are optional. `None` or an empty frame gives no round trips.
  A missing required column raises `KeyError`.
- `returns`: per-period portfolio returns. The analyzer uses them only for the account value, the turnover and the day counts.
- `initial_capital`: starting account value, default `100_000.0`.
- `prices`: optional bars. MultiIndex columns (instrument, field) with `high` and `low` fields, as in `strategy.instruments_data.prices`, or a frame with one close column per instrument.
  Trade timestamps must be the bar timestamps of this frame.
- `fill_at`: keyword-only, `"open"` or `"close"`, case and surrounding spaces ignored.
  It is required whenever `prices` is not `None`.
- Errors:
  - `ValueError` when `prices` is given (also an empty frame) and `fill_at` is `None`.
  - `ValueError` when `fill_at` is not `"open"` or `"close"`.
- No random numbers are used, so there is no seed.

## Outputs

- `round_trips`: `instrument`, `direction` (`"long"` or `"short"`), `quantity`, `entry_price`, `exit_price`, `entry_time`, `exit_time`, `entry_cost`, `exit_cost`, `pnl_gross` and `pnl_net` (currency), `holding_days` (calendar days), `return_pct`, `mfe_pct` and `mae_pct` (decimal returns on the entry price).
- `open_lots`: `instrument`, `direction`, `quantity`, `entry_price`, `entry_time`, `entry_cost`.
- `summary()` keys, by group:
  - account value: `net_profit`, `net_profit_pct`, `max_dd_dollar`, from `(1 + returns).cumprod() * initial_capital`;
  - counts: `total_trades`, `total_buy_trades`, `total_sell_trades`, `instruments`;
  - volume: `total_volume`, `total_lots`, `avg_trade_size`, `daily_turnover_pct`, `annualized_turnover_pct` (one-way: half the dollar volume over the mean account value);
  - commission: `total_commission`, `commission_pct` (percent of dollar volume; `Quantity * Price` when `TradeValue` is missing);
  - round trips: `total_round_trips`, `win_rate_trade`, `expectancy`, `largest_win`, `largest_loss`, `avg_win_dollar`, `avg_loss_dollar`, `avg_win_pct`, `avg_loss_pct`, `profit_factor_trade`, `avg_gain_loss_ratio_trade`, `avg_pnl_per_trade`, `max_consecutive_wins_trade`, `max_consecutive_losses_trade`, `long_round_trips`, `short_round_trips`, `long_win_rate`, `short_win_rate`;
  - holding: `avg_holding_days`, `median_holding_days`, `max_holding_days`, `min_holding_days`, `avg_holding_winners`, `avg_holding_losers`;
  - excursions: `avg_mfe_pct`, `median_mfe_pct`, `max_mfe_pct`, `avg_mae_pct`, `median_mae_pct`, `worst_mae_pct`;
  - consistency checks: `expected_trade_count_2x_rt`, `trade_to_rt_ratio`, `trades_per_round_trip`, `trade_rt_consistent` (ratio from 0.85 to 1.15), `round_trip_granularity`, `round_trip_interpretation`, `volume_consistency_ratio`, `volume_consistent` (ratio from 0.5 to 2.0), `rt_position_day_load` and its alias `position_overlap_ratio`.
- `summary_by_direction()` and `instrument_summary()`: `round_trips`, `gross_profit`, `gross_loss`, `net_profit`, `total_cost`, `profit_factor`, `win_rate`, `avg_trade`, `avg_win`, `avg_loss`, `largest_win`, `largest_loss`, `avg_holding_days`, `total_quantity`.

A win is a round trip with `pnl_net > 0`. A round trip with `pnl_net <= 0` counts as a loss.

## Limits and silent cases

- A `Side` value other than `"buy"` (any case) counts as a sell. The analyzer does not check the value.
- A negative `Quantity` reverses the side. The analyzer does not check the sign.
- An instrument without bars in `prices`, or a run without `prices`, gets excursions from the two fill prices only.
  MFE and MAE then only clip the gross return at zero. There is no warning.
- `prices` without `high` or `low` fields uses the close for the missing field. A close-only frame uses the close for both.
- An entry price that is not finite or not above zero gives `NaN` excursions.
- Limit and stop orders can fill inside a bar. No `fill_at` value is exact for them.
- Daily bars do not show the order of the high and the low inside a bar.
- The analyzer does not check that the bars and the fills use the same price adjustment.
- `profit_factor_trade` is infinite when no round trip has a loss below zero. The `profit_factor` of `summary_by_direction()` is then infinite only when there is a profit, and zero otherwise.
- `trade_rt_consistent` is `False` when one fill closes many lots, for example on a rebalancing rule. This is lot-level matching, not an error.
- `rt_position_day_load` divides the total calendar holding days of all round trips by the number of return periods. The units differ.
- Without a `DatetimeIndex` on `returns`, the annual turnover assumes 252 periods a year.
- Statistics count each round trip once, whatever its size.

## Implementation and runnable examples

- [`round_trips.py`](../backtester/portfolio/calc/round_trips.py): FIFO matching, excursions and statistics.
- [`position_loss_duration.py`](../backtester/portfolio/calc/position_loss_duration.py): position episodes from flat to flat.
- [W36 example](../strategies/example_weights_36_round_trips.py): round trips, excursions and position episodes of a two-stock trend rule.
- [Tests](../tests/test_round_trips.py): matching, costs, summaries, both fill timings, slipped fills, same-time fills and the order engine's blotter.
- [Usage guide](../docs/round-trips.md): the section "Sandbox results" has the results on real prices.

## Related engine examples

- [Reconcile an equity account](portfolio-accounting.md)
- [Separate execution price and cash fees](transaction-costs.md)

## Changelog

- 2026-12-30 — Link the related engine examples — ADR-431.

- 2026-12-05 — Add the FIFO round trips and trade excursions description — owner request; research toolkit addition, unreleased.

## Roadmap

- Warn when an instrument has no bars in `prices`, instead of using the fill prices only. No delivery date is set.
- Add a summary per position episode, with the realized profit and the excursions of each episode. No delivery date is set.
- Add excursion statistics weighted by quantity or by entry value. No delivery date is set.
- Add an MFE capture ratio: the realized return as a share of the MFE. No delivery date is set.
