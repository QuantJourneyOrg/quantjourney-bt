# Roadmap

This is the direction of travel for the QuantJourney Backtester, not a
schedule. Items are grouped by theme and listed without dates or ordering
commitments; priorities shift with user feedback. Nothing here is a promise of
delivery.

The guiding goal is unchanged: make research assumptions explicit, keep runs
reproducible, and close the gap between a good-looking backtest and one that
survives due diligence.

## Data Depth

- **Point-in-time (PIT) fundamentals.** [W42–W46](../_docs/cross-sectional.md) replay supplied fiscal versions.
  Verified source histories remain open work. The objective is company financials and derived ratios
  stamped with the date each figure actually became public, so strategies never
  see a number before it was knowable. Sourced from processed regulatory
  filings with restatement tracking.
- **Survivorship-free universes.** Historical index membership as it was on
  each date, including names that later delisted, so index backtests stop
  implicitly betting on today's winners.
- **Point-in-time reference data.** Temporal ticker mapping and sector/industry
  classifications, so long histories do not break on symbol changes.

## Accounting Fidelity

- **Corporate-actions ledger.** Dividends credited as real cash, delisting
  returns realized, and splits handled on position quantities - separating
  price return from total return in an auditable way.
- **Financing, borrow, and margin.** Short borrow fees, funding on leverage,
  and margin modeling - so long/short and futures research
  reflects the cost of carry instead of omitting it. This closes the borrow and
  financing assumptions noted in the README limitations.
- **Multi-currency accounting.** Converting non-base-currency positions and PnL
  to the portfolio's base currency for global and cross-asset books.

## Research Workflow

- **Faster reproducible starts.** Predefined data bundles for the example
  universes, so common strategies run in seconds without repeated data fetches.
- **Cross-sectional and factor tooling.** Version 0.15.0 includes ranks, sector adjustments,
  composite scores and outcome diagnostics. See [the guide](../_docs/cross-sectional.md).
  Historical classification coverage remains open.

## Research tools under review

- [Daily equity return attribution](alpha-decomposition.md). Reconcile net returns to cash, market exposure, timing, selection, sizing, costs, and residual.

- [Position loss duration](position-loss-duration.md). Count marked loss sessions for executed long and short equity positions.

- [Paired active-return inference](paired-inference.md). Estimate a daily active-return interval and a two-sided block-bootstrap p-value.

- [Randomized entry benchmark](randomized-entries.md). Replay observed and random entry signals with the same strategy rules.

- [Exposure-adjusted benchmark](exposure-benchmark.md). Compare opening equity exposure with a market and cash reference.

- [Interest on uninvested cash](cash-yield.md). Accrue interest on eligible equity cash across execution modes.

- [Multiple testing](multiple-testing.md). W32 adjusts the p-value of each strategy for the full set of variants tested together.

- [Permutation tests](permutation-test.md). W33 compares one rule and a complete parameter search with results from shuffled markets.

- [Drawdown simulations](monte-carlo-bootstrap.md). W34 resamples blocks of daily returns to estimate how often a loss reaches a chosen limit.

- [Parameter robustness](parameter-robustness.md). W35 checks whether the best settings and their neighbours keep their ranks in later periods.

- [Trade analysis](round-trips.md). W36 matches sales to the oldest open purchases and measures the price range each lot experienced after execution.

- [Crisis windows](crisis-analysis.md). W37 measures returns and drawdowns during historical crises. Benchmark comparisons require matching sessions.

- [Factor attribution](factor-attribution.md). W38 estimates how much market, momentum and low-volatility factors contributed to daily returns.

- [Exposure and turnover](exposures-turnover.md). W39 measures long and short exposure, turnover and each trade’s share of recorded daily volume.

- [Holding liquidity](liquidity.md). W40 compares holdings by price movement per dollar traded, daily price range and frequency of unchanged closes.

- [Stress scenarios](stress-scenarios.md). W41 replays historical periods on fixed holdings and compares one-day shocks with repeated daily shocks.

## Validation

- **Deeper overfit detection.** Combinatorial purged cross-validation and
  canonical CSCV probability of backtest overfitting on top of the existing
  walk-forward, pre-OOS purge, DSR and rolling rank-stability diagnostics.

## Reach

- **Multi-timeframe research.** Combining signals observed on one cadence with
  execution on another.
- **Richer reporting.** More report formats and interactive views alongside the
  current static charts and PDF tear sheets.

---

Have a request or a use case that is not covered? Feedback shapes what moves up
this list.
