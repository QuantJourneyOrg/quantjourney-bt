# Resample a strategy's return path with a block bootstrap

Use this check when a backtest gives one equity curve and you want to know how different the same daily returns could have looked in a different order. Give it the strategy's daily net returns. It builds many resampled paths and reports ranges for the final value, the total return, the CAGR, the Sharpe ratio and the maximum drawdown.

```python
from backtester.portfolio.calc.montecarlo import MonteCarloSimulation

mc = MonteCarloSimulation(daily_returns, n_sims=2000, block_size=21, seed=2026).run()
print(mc.summary["median_max_dd"], mc.summary["dd_5pct"])
print(mc.bust_probability(threshold=-0.30), mc.goal_probability(target=0.0))
print(mc.var_at_horizon(confidence=0.95))
```

How it works:

- Each path is one stationary-bootstrap index sequence (Politis and Romano, 1994) from `backtester.walkforward.statistics.aggregation.stationary_bootstrap_indices`. A new block starts on each session with probability `1 / block_size`, so `block_size` is the mean block length. A block that reaches the last return continues with the first return. Because of this wrap-around, each return has the same chance to be drawn.
- `horizon` sets the path length. The default is the number of returns. A horizon longer than the sample joins independent paths of sample length; each join starts a new block. A shorter horizon uses the first `horizon` positions of one path.
- Each path starts at `initial_nav` and compounds the drawn returns. The class keeps all paths in `nav_paths` and `drawdown_paths`, each `n_sims x (horizon + 1)`.
- `summary` holds percentiles across paths. `dd_5pct` is the deep tail of the maximum drawdown (5% of paths fell further). `dd_95pct` is the mild end. `worst_dd` is the deepest path.
- `bust_probability(threshold)` is the share of paths whose maximum drawdown is at or below `threshold` (`<=`). `goal_probability(target)` is the share of paths whose total return is at or above `target` (`>=`). `var_at_horizon(confidence)` is the `(1 - confidence)` percentile of total return. It is a signed return, not a positive loss: over a long horizon it can be a gain.
- `percentile_path(pct)` is the percentile at each session, across paths. It is not one simulated path.

Requirements and limits:

- An explicit integer `seed`, as a keyword. The class has no default seed, and `run()` raises `TypeError` for `None`, a `bool`, a float or any other non-integer seed. The same seed and inputs give the same paths.
- At least `block_size` returns after `NaN` values are dropped; otherwise `run()` raises `ValueError`. The class drops `NaN` values silently, so the sessions on each side of a gap become neighbors.
- Use an integer `block_size`. A float is truncated by the index helper (2.5 draws blocks of mean length 2), but `summary` reports the float. `block_size` below 1 is set to 1. `block_size=1` draws each return independently and removes all dependence between sessions. Use it only as a reference, not as the result.
- `horizon=0` means the full sample.
- CAGR and Sharpe use 252 periods a year, also for returns that are not daily. The Sharpe ratio uses the population standard deviation and no risk-free rate.
- The bootstrap resamples the returns that the strategy earned. It does not run the strategy again on new prices. It keeps the sample mean, so the median path stays near the historical result by design. The information is in the spread and in the drawdowns.
- A path cannot contain a day worse than the worst day in the sample, or a regime that the sample does not contain.
- Long blocks can copy the worst historical episode in one piece. Then many paths have the same maximum drawdown as history. At a threshold equal to that value, `bust_probability` counts a copy only when rounding puts it at or below the threshold. Use a threshold that is not an observed value, or report the share of copies separately.
- Report two or three block lengths. A conclusion that depends on one block length is fragile.

## Sandbox results

[`example_weights_34_monte_carlo_bootstrap.py`](../strategies/example_weights_34_monte_carlo_bootstrap.py) runs a trend filter on the 50-stock local file. On the last session of each month, it picks each stock above its 200-session average at 1/50 of the account. The picks trade on the next session, and the default daily policy resets them to their target weights every session. Trading costs are 5 basis points. Its daily net returns from 1 September 2017 to 30 October 2026 (2,303 sessions) made 109.28%, a CAGR of 8.42%, with a maximum drawdown of -18.76%. With 2,000 paths and seed 2026, the median maximum drawdown was -16.39%, -17.23% and -18.76% for mean blocks of 5, 21 and 63 sessions. The 5th percentile of the maximum drawdown was -26.83%, -27.83% and -25.47%. The share of paths that fell further than history was 32.35%, 35.15% and 28.55%. At a mean block of 63 sessions, many paths copied the 2020 fall in one block and so had exactly the historical drawdown; the example therefore uses a threshold `1e-9` below the historical value. The share at or below -30% was 1.95%, 2.55% and 1.10%. The 5th percentile of total return (`var_at_horizon(0.95)`) was 33.34%, 36.32% and 40.21%. The 50 stocks are today's survivors, so the sample mean is likely too high.

The focused tests cover the seed contract, the draw order, the wrap-around, equal draw rates for the first and last returns, horizons shorter and longer than the sample, short samples, dropped `NaN` values, the probability queries and the summary. Run `python -m pytest -q tests/test_montecarlo.py`.

[Technical reference](../_docs/monte-carlo-bootstrap.md)
