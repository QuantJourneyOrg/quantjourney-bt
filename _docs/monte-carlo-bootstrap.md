Tags: backtester, research-toolkit, bootstrap, path-risk
Created: 2026-12-05
Updated: 2026-12-05
ADRs: ADR-431 (related execution correctness constraints)
Repos: quantjourney-bt

# Block-bootstrap Monte Carlo simulation of a return path

Status: implemented in the source checkout. This addition is not a tagged package release.
A backtest gives one path: the period returns in the order in which they happened. `MonteCarloSimulation`
resamples those returns into many paths and reports ranges for the final value, total return, CAGR, Sharpe
ratio and maximum drawdown. It is in `backtester/portfolio/calc/montecarlo.py`.

## What it answers

- Problem: one maximum drawdown is one sample. A different order of similar days can give a deeper fall.
  The maximum drawdown is the largest fall from a peak to a later low.
- Use it after a full simulation, on the strategy's daily net returns from the first invested session.
  Use it to read a range for the drawdown, the share of paths below a loss limit, and a percentile of the
  total return at the end of the horizon.
- Do not use it as a forecast, a test of skill, or a stress test. It resamples the returns that the strategy
  earned. It does not run the strategy again on new prices, and it cannot make a day worse than the worst
  day of the sample.

## Module boundaries

| Name | Responsibility |
|---|---|
| `MonteCarloSimulation` | Dataclass. Holds the inputs, the paths and the summary. |
| `MonteCarloSimulation.run()` | Checks the seed and the sample, draws the paths, fills `nav_paths`, `drawdown_paths` and `summary`. Returns `self`. |
| `bust_probability(threshold=-0.20)` | Share of paths whose maximum drawdown is at or below `threshold`. |
| `goal_probability(target=0.50)` | Share of paths whose total return is at or above `target`. |
| `var_at_horizon(confidence=0.95)` | The `(1 - confidence)` percentile of total return at the horizon. |
| `percentile_path(pct)` | Percentile of the account value at each step, across paths. |
| `stationary_bootstrap_indices` | In `backtester/walkforward/statistics/aggregation.py`. Draws one index path. |

The class draws no figures and writes no files.

## Use it

```python
from backtester.portfolio.calc.montecarlo import MonteCarloSimulation

mc = MonteCarloSimulation(daily_returns, n_sims=2000, block_size=21, seed=2026).run()
print(mc.summary["median_max_dd"], mc.summary["dd_5pct"], mc.summary["worst_dd"])
print(mc.bust_probability(threshold=-0.30), mc.goal_probability(target=0.0))
print(mc.var_at_horizon(confidence=0.95))
```

`daily_returns` is a `pd.Series` of net returns as fractions (0.01 is 1%).

## How it works

1. `run()` checks the seed, drops `NaN` values and keeps the values in their given order.
2. It sets the horizon `T` to `horizon`, or to the number of returns `n` when `horizon` is `None` or `0`.
3. For each path, it calls `stationary_bootstrap_indices(n, rng, block_size)`. This is the stationary
   bootstrap of Politis and Romano (1994): blocks of consecutive returns with random lengths. A new block
   starts at each position with probability `1 / block_size`, at a random return. Otherwise the path takes
   the next return. After the last return, it continues with the first (wrap-around). Each return therefore
   has the same chance to be drawn at each position.
4. A horizon shorter than `n` uses the first `T` positions of one index path. A longer horizon joins
   `ceil(T / n)` independent index paths and cuts the result to `T`. Each join starts a new block.
5. Each path compounds the drawn returns from `initial_nav`. The drawdown is the fall from the highest value
   so far.
6. The summary takes medians and percentiles across paths (NumPy linear interpolation).

```text
V[j, 0] = initial_nav
V[j, t] = initial_nav * prod_{s<=t} (1 + r[tau_j(s)])
D[j, t] = V[j, t] / max_{u<=t} V[j, u] - 1          MDD[j] = min_t D[j, t]
CAGR[j] = (V[j, T] / initial_nav) ** (252 / T) - 1
Sharpe[j] = 252 * mean(path returns) / (sqrt(252) * std(path returns, ddof=0)); 0 when std = 0
bust_probability(c) = mean_j( MDD[j] <= c )
goal_probability(g) = mean_j( R[j] >= g ),  R[j] = V[j, T] / initial_nav - 1
var_at_horizon(a)   = percentile_j( R[j], 100 * (1 - a) )
```

## Inputs and contracts

- `returns`: a `pd.Series` of period returns. The index is not read: no date, order or frequency check.
- `n_sims` (default 1000), `block_size` (default 21), `horizon` (default `None`), `initial_nav` (default 1.0).
- `seed`: required and keyword-only. Without it, the constructor raises `TypeError`. `run()` accepts only an
  integer (`int` or a NumPy integer). `None`, `bool`, `float` and other types raise `TypeError` in `run()`,
  not in the constructor. The same seed and inputs give the same paths.
- `run()` raises `ValueError` when fewer than `block_size` returns remain after `NaN` values are dropped.
  An empty or all-`NaN` series also raises this error.
- `bust_probability`, `goal_probability` and `var_at_horizon` raise `RuntimeError("Call .run() first")`
  before `run()`.
- Errors from NumPy or pandas, not from the class: a negative `horizon` raises `ValueError`;
  `confidence` outside 0 to 1, or `pct` outside 0 to 100, raises `ValueError`; a NumPy array instead of a
  Series raises `AttributeError`; `percentile_path` before `run()`, and `n_sims=0`, raise `IndexError`.

## Outputs

- `nav_paths`, `drawdown_paths`: arrays of shape `(n_sims, T + 1)`. Column 0 is the start value.
  Drawdowns are fractions, zero or below.
- `summary` keys: `n_sims`, `horizon` (`T`), `block_size` (after the clamp to at least 1);
  `median_final_nav`, `mean_final_nav`, `nav_5pct`, `nav_25pct`, `nav_75pct`, `nav_95pct` (account value);
  `median_total_return`, `mean_total_return` (fractions); `median_cagr`, `cagr_5pct`, `cagr_95pct`;
  `median_sharpe`, `sharpe_5pct`, `sharpe_95pct` (annualized); `median_max_dd`, `dd_5pct`, `dd_25pct`,
  `dd_75pct`, `dd_95pct`, `worst_dd` (fractions, zero or below).
- `dd_5pct` is the deep tail: 5% of paths fell further. `dd_95pct` is the mild end.
- `var_at_horizon` returns a signed total return, not a positive loss. Over a long horizon it can be a gain.
- `percentile_path` is a percentile at each step. It is not one simulated path.

## Limits and silent cases

- `NaN` values are dropped without a warning. The returns on each side of a gap become neighbors.
- `block_size` below 1 is set to 1. `block_size=1` draws each return independently and removes all
  dependence between periods. The index helper truncates a non-integer `block_size` to an integer, but
  `summary["block_size"]` still shows the given value.
- `horizon=0` means the full sample.
- 252 periods a year is fixed for CAGR and Sharpe, also for weekly or monthly returns. The Sharpe ratio uses
  no risk-free rate.
- Each path keeps the sample's mean return. The median path stays near the historical result by design.
- The wrap-around joins the last return to the first. That join did not happen in the market.
- Long blocks can copy the worst historical episode in one piece. Many paths then have exactly the historical
  maximum drawdown. At a threshold equal to that value, `bust_probability` counts a copy only when rounding
  puts it at or below the threshold. The docstrings say "exceeding"; the comparisons include equality.
- Infinite returns are not rejected. A return at or below -1 gives a zero or negative account value. The
  summary can then contain `NaN` values, with NumPy warnings only.
- A path with zero standard deviation gets a Sharpe ratio of 0.0.
- `n_sims` is not validated. Memory grows as `2 * n_sims * (T + 1)` floating-point numbers.
- The block length is the caller's choice. The class does not estimate it.

## Implementation and runnable examples

- [`montecarlo.py`](../backtester/portfolio/calc/montecarlo.py): `MonteCarloSimulation`.
- [`aggregation.py`](../backtester/walkforward/statistics/aggregation.py): `stationary_bootstrap_indices`.
- [W34 example](../strategies/example_weights_34_monte_carlo_bootstrap.py): a trend-filtered 50-stock basket,
  2,000 paths at three block lengths, against the historical path.
- [Tests](../tests/test_montecarlo.py): seed contract, draw order, wrap-around, edge draw rates, horizons,
  short samples, dropped `NaN` values, queries and summary.
- [Guide](../docs/monte-carlo-bootstrap.md): usage and the results on real prices (section "Sandbox results").

## Changelog

- 2026-12-05 — Add the block-bootstrap Monte Carlo description — owner request; research toolkit addition, unreleased.

## Roadmap

- Add a strict or tolerance option to `bust_probability` and `goal_probability`, for thresholds equal to an
  observed value. No delivery date is set.
- Add a `periods_per_year` parameter in place of the fixed 252. No delivery date is set.
- Add a risk-free rate and a choice of standard deviation for the Sharpe ratio. No delivery date is set.
- Add a data-driven block length (Politis and White, 2004). No delivery date is set.
- Validate `n_sims`, `horizon` and finite returns with clear errors. No delivery date is set.
