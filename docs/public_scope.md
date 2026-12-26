# Public Scope

This repository is the open-source distribution of the QuantJourney
Backtester. It is developed alongside the QuantJourney platform; this page
documents what ships here versus what is provided by the hosted platform.

## Included in this repository (Apache-2.0)

- [Interest on uninvested cash](cash-yield.md). Accrue interest on eligible equity cash across execution modes.
- [Exposure-adjusted benchmark](exposure-benchmark.md). Compare opening equity exposure with a market and cash reference.
- [Randomized entry benchmark](randomized-entries.md). Replay observed and random entry signals with the same strategy rules.
- [Paired active-return inference](paired-inference.md). Estimate a daily active-return interval and a two-sided block-bootstrap p-value.
- [Position loss duration](position-loss-duration.md). Count marked loss sessions for executed long and short equity positions.
- [Daily equity return attribution](alpha-decomposition.md). Reconcile net returns to cash, market exposure, timing, selection, sizing, costs, and residual.
- [Romano-Wolf stepdown](multiple-testing.md). Family-corrected p-values for many strategy variants from one joint block bootstrap.
- [Monte Carlo permutation test](permutation-test.md). Rank a strategy, or a whole search, against shifted weights or scrambled prices.
- [Block-bootstrap Monte Carlo](monte-carlo-bootstrap.md). Stationary-bootstrap ranges for total return, drawdown and loss thresholds.
- [Parameter robustness](parameter-robustness.md). In-sample and out-of-sample parameter surfaces with rank and plateau measures.
- [Round trips with MAE and MFE](round-trips.md). FIFO trade matching with excursions measured after the fill.
- [Crisis-period analysis](crisis-analysis.md). Return, volatility, drawdown, Sharpe ratio and beta in named crisis windows, with a bundled period table. Numbers only; the crisis plot pack is on the hosted platform.
- [Factor attribution](factor-attribution.md). Least-squares factor betas, alpha and per-period factor contributions (point estimates).
- [Exposures and turnover](exposures-turnover.md). Market value, long and short exposure, dollar turnover and volume participation.
- [Liquidity measures](liquidity.md). Amihud illiquidity, average daily range and zero-return days.
- [Stress scenarios](stress-scenarios.md). Historical windows and additive or multiplicative shocks.
- Deterministic backtesting engine: portfolio accounting, order lifecycle
  (market, limit, stop, stop-limit, trailing, bracket, OCO), rebalancing
  modes, transaction-cost and slippage models.
- Shared execution simulator and contract-aware portfolio ledger, including
  portfolio-of-strategies allocation and pre-trade risk controls.
- Walk-forward validation and optimization: rolling, expanding and anchored
  folds with explicit pre-OOS purging; fail-closed date-bounded refits; grid
  search and Optuna (TPE); deflated Sharpe with effective-trial reporting;
  rolling top-K rank stability and overfit-ratio interpretation.
- 75 Python examples in the 0.15.0 source (50 weight-based, 20 order-based, 5 validation or optimization workflows)
  with sample modes that require no account. W26 uses an explicitly empty
  observation archive by default. W42–W50 accept versioned USD statements from local files, FMP or EODHD and
  compare quarterly selections with an eligible equal-weight basket.
  [See the source guide](../_docs/cross-sectional.md) for replay and provider limitations.
- Static report generation: metrics, PNG chart pack, and a static HTML
  dashboard.
- Validated local daily USD equity CSV input, with an explicit universe option for the daily SMA example.
- SDK client for the QuantJourney Data Gateway (optional; the bundled sample-data
  path runs fully offline).

## Provided by the hosted platform (not in this repository)

- Market data warehouse and authenticated data APIs.
- Interactive dashboards and hosted report sharing.
- PDF factsheets, narrative report generation, and extended diagnostic
  plot packs (crisis charts, trade blotter, execution traces).
- Data ingestion, scheduling, and platform orchestration.

The split is intentional: everything needed to run, validate, and trust a
backtest locally is open source; hosted convenience and data services are
part of the platform at [quantjourney.cloud](https://backtester.quantjourney.cloud).
