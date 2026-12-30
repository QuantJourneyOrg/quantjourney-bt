Tags: backtester, research-toolkit, liquidity
Created: 2026-12-05
Updated: 2026-12-30
ADRs: ADR-431 (related execution correctness constraints)
Repos: quantjourney-bt

# Liquidity measures for each holding

The 0.20.0 source distribution includes this guide.
The module measures how easily a stock trades, from daily data: the Amihud illiquidity, the average daily range and the share of zero-return days.
It lives in `backtester/portfolio/calc/liquidity.py`. Each function takes daily series for one instrument and returns one number.

## What it answers

A backtest fills every order at the price it asks for. A real trade in a thinly traded stock moves the price.
The Amihud illiquidity is the mean of the absolute daily return divided by the daily dollar volume. Dollar volume is the close times the number of shares traded. A large value means that a small trade went with a large price move.
The average daily range is the mean of the daily high minus low, divided by a reference price. A zero-return day is a day on which the return is exactly zero.

Use the module to:

- rank the stocks of a universe by price move per dollar traded;
- weight the values by the holdings of a run, and compare the long and the short side with the universe;
- find stocks whose values come from stale prices or near-zero volume.

Do not use it as a cost estimate or a capacity estimate. It ranks stocks. It does not give the cost of a trade at a given size. Daily data cannot show the bid-ask spread or the depth of the order book.

## Module boundaries

| Function | Responsibility |
|---|---|
| `amihud_illiquidity` | Mean of absolute return divided by the volume measure. |
| `average_daily_range` | Mean of (high − low) divided by `nav`. |
| `zero_return_days_ratio` | Share of non-missing returns that are exactly zero. |
| `compute_liquidity_summary` | The three values in one dict. |

The package `backtester.portfolio.calc` does not re-export the module. Import from the module path.

## Use it

```python
from backtester.portfolio.calc.liquidity import compute_liquidity_summary

feature = strategy.instruments_data.get_feature
close, high, low, volume = feature("close"), feature("high"), feature("low"), feature("volume")
returns = feature("adj_close").pct_change(fill_method=None)  # gaps stay NaN

summary = compute_liquidity_summary(
    returns=returns["AAPL"],
    volume_proxy=close["AAPL"] * volume["AAPL"],  # dollar volume
    high=high["AAPL"],
    low=low["AAPL"],
    nav=close["AAPL"],  # divide the range by the close of the same stock
)
amihud_bp_per_100m = summary["amihud_illiquidity"] * 1e12
```

## How it works

1. `amihud_illiquidity` inner-joins `returns` and `volume_proxy` on their dates. It replaces zero volume with NaN, divides the absolute return by the volume and drops infinite ratios. The result is the mean of the remaining ratios.
2. `average_daily_range` inner-joins `high` and `low`, then joins the result with `nav`. It divides the range by `nav`, with zero `nav` replaced by NaN, and takes the mean.
3. `zero_return_days_ratio` drops missing returns and counts the returns equal to zero. `-0.0` counts as zero.
4. `compute_liquidity_summary` calls the three functions.

```text
ILLIQ_i = (1 / D_i) * sum_t |r_it| / VOL_it        over D_i dates with both values and VOL_it != 0
ADR_i   = (1 / N_i) * sum_t (H_it - L_it) / nav_t  over N_i dates shared by the three series, nav_t != 0
Z_i     = count(r_it == 0) / count(r_it not missing)
bp per 100 million = ILLIQ * 1e4 * 1e8 = ILLIQ * 1e12   (with VOL in dollars)
```

## Inputs and contracts

- Each argument is a `pandas.Series` with dates as the index, for one instrument.
- `amihud_illiquidity(returns, volume_proxy)`: the result is per unit of `volume_proxy`. Pass dollar volume, close times volume, to get the absolute return per dollar traded, as Amihud (2002) defines it.
- `average_daily_range(high, low, nav)`: the result is a range ratio only when `nav` is on the scale of `high` and `low`. Pass the close of the same stock.
- `zero_return_days_ratio(returns)`: use returns from the adjusted close with `fill_method=None`. A filled price gap becomes a zero return.
- `compute_liquidity_summary(*, returns, volume_proxy, high=None, low=None, nav=None)`: all arguments are keyword-only. Positional arguments raise `TypeError`.
- The functions use no random numbers and take no seed. No function raises its own error.

## Outputs

- `amihud_illiquidity`: a float, per unit of `volume_proxy`. NaN for missing input, empty input, no shared date or zero volume on every date.
- `average_daily_range`: a float ratio, or `None`. `None` when an input is `None`, or when `high` and `low` share no date. NaN when `nav` shares no date with them.
- `zero_return_days_ratio`: a float from 0 to 1. NaN for missing input, empty input or all-NaN returns.
- `compute_liquidity_summary`: a dict with the keys `amihud_illiquidity`, `avg_daily_range` and `zero_return_days`. `avg_daily_range` is `None` unless `high`, `low` and `nav` are all given.

## Limits and silent cases

- The functions do not scale or annualize. They use the whole window that you pass, so the values describe that window. They are not point-in-time signals.
- The Amihud value is a mean of daily ratios. A few days with a very small volume can dominate it. The module has no screen for stale data or for a minimum number of days.
- `amihud_illiquidity` keeps a negative `volume_proxy`. A negative ratio can cancel a positive one.
- `average_daily_range` divides by any `nav`. With an account value as `nav`, the number has no meaning, and the function does not detect this.
- `average_daily_range` does not check that the high is at least the low. A high below the low gives a negative range.
- A dividend-adjusted close makes the early dollar volume of a dividend payer too small, if the volume is in real shares. The Amihud value is then too large.
- The module has no capacity estimate, such as the days needed to sell a position at a share of volume.

## Implementation and runnable examples

- [`liquidity.py`](../backtester/portfolio/calc/liquidity.py): the four functions.
- [W40 example](../strategies/example_weights_40_liquidity.py): per-stock values for a universe, and holdings-weighted Amihud values by year with a screen of more than 200 valid days per stock-year.
- [`test_liquidity.py`](../tests/test_liquidity.py): hand-computed values for the zero-volume rule, the unit of the volume measure, date alignment, `None` and NaN cases, and the summary.
- [Guide](../docs/liquidity.md): usage and requirements. Results on real data are in its section "Sandbox results".

## Related engine examples

- [Estimate the cost and feasibility of a trade](market-impact.md)

## Changelog

- 2026-12-30 — Link the related engine examples — ADR-431.

- 2026-12-05 — Add the liquidity measures description — owner request; research toolkit addition, unreleased.

## Roadmap

- `amihud_illiquidity` will drop or reject a negative `volume_proxy`. No delivery date is set.
- `average_daily_range` will reject or flag a high below the low. No delivery date is set.
- The module will offer the Amihud value in basis points per 100 million traded. No delivery date is set.
- The module will offer a stale-data screen, such as a minimum number of days with volume. No delivery date is set.
- The module will offer a days-to-liquidate capacity estimate. No delivery date is set.
