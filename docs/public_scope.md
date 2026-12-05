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
- Deterministic backtesting engine: portfolio accounting, order lifecycle
  (market, limit, stop, stop-limit, trailing, bracket, OCO), rebalancing
  modes, transaction-cost and slippage models.
- Shared execution simulator and contract-aware portfolio ledger, including
  portfolio-of-strategies allocation and pre-trade risk controls.
- Walk-forward validation and optimization: rolling, expanding and anchored
  folds with explicit pre-OOS purging; fail-closed date-bounded refits; grid
  search and Optuna (TPE); deflated Sharpe with effective-trial reporting;
  rolling top-K rank stability and overfit-ratio interpretation.
- 51 example strategies (26 weights-based, 20 order-based, 5 walk-forward)
  with sample modes that require no account. W26 uses an explicitly empty
  observation archive by default; non-empty replay requires supplied observations.
- Static report generation: metrics, PNG chart pack, and a static HTML
  dashboard.
- Validated local daily USD equity CSV input, with an explicit universe option for the daily SMA example.
- SDK client for the QuantJourney cloud API (optional; the bundled sample-data
  path runs fully offline).

## Provided by the hosted platform (not in this repository)

- Market data warehouse and authenticated data APIs.
- Interactive dashboards and hosted report sharing.
- PDF factsheets, narrative report generation, and extended diagnostic
  plot packs (crisis analysis, trade blotter, execution traces).
- Data ingestion, scheduling, and platform orchestration.

The split is intentional: everything needed to run, validate, and trust a
backtest locally is open source; hosted convenience and data services are
part of the platform at [quantjourney.cloud](https://backtester.quantjourney.cloud).
