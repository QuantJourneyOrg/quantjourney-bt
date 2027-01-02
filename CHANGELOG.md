# QuantJourney Backtester Changelog

## 0.24.0 - 2027-01-02

- Require a decision date for observations and financial statements. Bound the quarterly view to the actual decision.
- Support explicit USD stock declarations in `equity_symbols`. Reject conflicts with known instrument terms.
- Add `run_holdout` for two time-ordered local accounts. Freeze the training report before the test run.

### Migration

Pass `decision_date` for a single observation or a complete history. The historical examples use the last visible session as the cutoff.
Declare ordinary USD equities explicitly. Use `contract_specs` for other contracts. Keep the existing research cutoff for retrospective analysis only.

## 0.23.1 - 2027-01-02

- Limit target weights after the last risk model. Leave excluded inverse-volatility allocations in cash.
- Start volatility control after 20 complete prior returns or a shorter configured window. Exclude the opening zero from risk estimates. Reject misaligned volatility inputs.
- Mark deflated Sharpe and break-even cost verdicts as unverified when the out-of-sample score is missing.
- Label fast position units. Warn when direct orders ignore a nonzero cash buffer.
- Use a neutral chart label when the caller omits the benchmark name. Use metric schema 0.23.1.

### Migration

Read `diagnostic_pbo` for the raw probability of backtest overfitting. Both `pbo` and `headline_pbo` require ten distinct paths and all 70 partitions.
Set an integer seed for both random research tests. Direct order metadata now shows a null effective buffer.
Compare earlier volatility estimates and final limits before you compare historical returns.

## 0.23.0 - 2027-01-02

- Permit positive fixed slippage with zero commission. Require the zero profile when both fixed costs are zero.
- Mark fold verdicts as unverified when the out-of-sample Sharpe ratio is missing, invalid or not finite. Include efficiency in the loss check.
- Check each bracket and the number of risk decisions before submitting any part of a batch.
- Round calculated percentage exits to the contract tick. Reject explicit prices between ticks.
- Record the input manifest, dated universe and terminal proceeds. Use the effective funding profile. Keep a separate status for journal verification.
- Reset the sample override on each fetch. Include external observations and risk models in the configuration.
- Carry compatible daily equity positions across refits. Include switching costs and the final sale. Keep incompatible folds diagnostic.
- Verify saved folds against the input history, factory inputs, bound object state and settings. Apply grid limits before building combinations.
- Apply position limits in monthly research. Exclude stale trial accounts from selection. Report the reason for missing short-period growth.
- Submit purchases in the O17 example by momentum rank. Test accounting, risk and timing invariants. Require 75 percent statement coverage in CI.

### Migration

Use a positive `step_months` and a drift threshold for partial rebalancing.
Use a new checkpoint directory for changed inputs. Check `continuous_account` before using a combined score.
Check the closing cash balance separately from the marked account in monthly and quarterly studies.
Declare dated membership or `membership="unverified_fixed_universe"` for cross-sectional strategies.
Use raw orders for terminal proceeds. Check the [migration guide](_docs/migration.md).
Keep the input manifest with the account. Check the effective risk-free rate and the data source.
A local journal without an external checkpoint has status `unanchored`.
Supply only non-sensitive parameters. The journal stores the configuration with its fingerprint.

## 0.22.0 - 2027-01-02

- Identify the benchmark price basis on local charts.
- Connect both order routes to the equity event and financing ledgers. Include unpaid claims in pre-trade account value.
- Keep protective orders active through partial fills. Check maintenance at the open and close.
- Verify trial calendars. Evaluate warm starts again and reserve the holdout before all research calculations.
- Exclude synthetic overlap from inference. A failed permutation makes its p-value unavailable.

- Separate futures settlement from exposure. Use the actual source column for indicator names.
- Check the inputs to a next-open comparison. Report the residual after a split during liquidation.

### Migration

The default limit for `max_stale_exposure` is zero. Supply exchange dates in `expected_sessions`.
The ledger keeps unverified accounts. Headline metrics exclude them.
Check `missing_execution_prices` separately. The account ends at the first nonpositive closing NAV.

The `Backtester` default fee is one basis point in all three modes. For a zero-cost comparison, set `cost_profile="zero"`.
Orders limit margin to equity. Set `allow_unlimited_margin=True` to permit an uncapped account.
Check the weight multiplier `gross_scaler`. Set `allow_leverage=True` for fast short or leveraged targets with free financing.
Use names such as `SMA_50_adj_close` in the indicator table. The legacy feature lookup issues a deprecation warning.
Use exposure and margin fields for futures. Settlement moves gains and losses into cash.

For raw equity orders, pass `equity_events`, `financing`, `price_basis="raw"` and `fill_at="open"` to the constructor.
Set `cash_buffer` explicitly for weight targets. Reconcile unpaid claims before you compare buying power.
Split, dividend and delisting events can share one date. Use one event of each kind per symbol.

Use the [migration guide](_docs/migration.md). Specify contract terms for unregistered instruments.
Margin limits now reserve pending orders. Partial fills count toward expiry.
A good-till-cancelled limit can retry after a failed fill check. Use distinct order IDs.
Use an explicit seed for random allocations. Replace the drawdown threshold with a nonpositive `max_drawdown_floor`.
Use `reveal_holdout()` once on the same completed account. Supply `expected_sessions` to standalone optimizers for exchange holidays.
Use `walk_forward_top_k_rank_failure_rate` in place of `pbo`.
FMP capitalization requires a dated observation from an earlier day.

## 0.21.1 - 2027-01-02

- Prevent a rebalance from moving unavailable allocations into other positions.
- Apply only earlier dated allocations to the opening return. Keep intraday benchmark timestamps and identify raw price returns.
- Preserve the first book return and frozen sleeve units. Record current gross exposure between risk parity calculations.
- Exclude identical return paths from selection tests. Reject invalid bootstrap blocks.
- Apply the final commission rate to excess quantity. Keep separate budgets for long and short exposure.
- Check volatility history and report risk model fallbacks. Correct period counts, benchmark labels, crisis coverage and metric display.

### Migration

Read the [migration guide](_docs/migration.md) before you compare runs. Use pandas 2.2, NumPy 1.26 and SciPy 1.11.1 or later.
Fixed basis point commissions now default to zero minimum. The tiered minimum defaults to 0.35.
Set the minimum explicitly to keep a different schedule. Set `allow_short=True` to short a book sleeve.
Supply a complete inverse volatility window. A volatility target uses at least 20 returns or the configured shorter window.
CAGR uses calendar time and requires 20 sessions. A constant return path has no reported Sortino ratio.
Crisis returns start after the base date. A cost multiplier includes market impact.

## 0.21.0 - 2027-01-02

- Return a result from successful runs. Add an optional [daily research report](_docs/research-report.md) with JSON export, drawdowns, crisis analysis, benchmark comparisons and threshold checks.
- Add fast weight replay checks for execution delays, costs, volume participation, alternative allocations and risk contributions. Compare a separate next-open account when supplied.
- Use supplied trials for selection and walk-forward checks. Exclude a declared holdout from selection and permutation tests.
- Verify [risk parity](_docs/risk-management.md#verify-equal-risk-contributions) against normalized contributions. Reject invalid covariance and unconverged solutions. W19 allocations can change.

## 0.20.0 - 2026-12-30

- Charge daily equity accounts for debit balances and short positions at explicit annual rates. Schedule liquidation after a maintenance breach. Report positions that remain open.

## 0.19.0 - 2026-12-30

- Replay explicit splits, ex-date dividend claims, payments and terminal proceeds on raw daily equity bars. Restrict new positions to historical members when supplied.

## 0.18.0 - 2026-12-30

- Add a standalone combinatorial purged cross-validation evaluator. It accepts split-specific fits or selects among fixed return series. The chronological walk-forward engine remains separate.
- Count distinct paths on the dates used for symmetric selection tests. Export strict and inclusive median diagnostics. Keep the ten-path reporting threshold.
- Add a local POSIX experiment journal with SHA-256 links, configuration and artifact fingerprints, trial outcomes and optional checkpoint verification.

## 0.17.2 - 2026-12-28

This release includes the execution and validation changes from 0.17.0 and 0.17.1.

- Treat Sharpe as undefined when returns are constant. Keep valid flat periods in the account history and flag incomplete walk-forward windows.
- Exclude undefined scores from grid search and Optuna. If no trial has a valid score, report no winner.
- Omit undefined Sharpe estimates from bootstrap intervals, Monte Carlo summaries and statistical tests. Keep the simulated account paths.
- Store undefined scores as null in walk-forward checkpoints and optimization exports. Show unavailable scores as n/a in text summaries.

## 0.17.1 - 2026-12-28

Source update included in 0.17.2.

- Match orders by event, order type and submission sequence. A cancellation cannot give an instrument priority on a later date.
- Add `compute_half_weight_change()`. Keep `compute_turnover()` as a deprecated alias. Use `compute_advanced_turnover()` for trading.
- Apply the annual risk-free rate to Sharpe calculations, including optimization and resampling. Use sample volatility for simulated paths.
- Label overlapping test returns as `synthetic_overlap_mean`. Concatenated test windows also lack continuous position and cash accounting.
- Record the actual margin and gross leverage limits. Default direct orders can use borrowed cash without a financing charge.

## 0.17.0 - 2026-12-28

Source update included in 0.17.2.

### Execution and portfolio controls
- Use the available mark at each event. Reject future feature requests. Apply the cash and risk checks to each fill before booking it.
- Reserve pending increases. Reject non-finite inputs. Delay new trailing levels until the next bar.
- Add opt-in staged funding for long-only target orders. The default conservative policy can still reject an unfunded purchase.
- Check final position limits and cash reserves. Keep missing volatility history distinct from measured risk.
- Require an observed opening quote for next-open market orders. Process opening orders before intraday triggers across symbols.
- Store pre-trade account value and contract notional with booked fills. Use both fields for validation turnover.
- Compare linked test windows with one continuous account in quarterly and selected monthly ETF studies.
- See the [local migration guide](_docs/local-csv.md#migrate-a-local-study-from-0160).

### Measurement and validation
- Use traded value and pre-trade portfolio value for turnover. Keep implied weight trades separate from fills.
- Calculate recovery from monetary drawdown. Include the starting value in drawdown checks. Account for fractional mass in historical expected shortfall.
- Identify the benchmark and the scope of each shock. Check matched quantities and fees independently of trade counts.
- Separate rolling rank failure from the probability of backtest overfitting (PBO). Suppress headline PBO below ten distinct return paths.
- Add optional volume limits to capacity studies. Historical volume limits do not establish executable liquidity.

### Migration
- Use `rolling_rank_failure_rate` for the rolling validation statistic. Recalculate metrics before comparing results with earlier reports.
- Select `funding_policy="staged"` explicitly for a separate funded replay. Orders that need sale proceeds can execute later.
- These changes do not reconstruct historical index membership or original filing versions.

## 0.16.0 - 2026-12-27

### Quarterly strategy validation
- Replay long-only equity targets at the next open. Exclude stocks before their first quote and reject missing sessions after listing.
- Compare holding counts and cash reserves. Refit on rolling training windows with a gap before each test. Save training decisions and out-of-sample returns.
- Check daily account values against the strategy run. Trace quarterly decisions through order retries and fills.

### Trading capacity and research diagnostics
- Estimate market impact from each stock's previous 20 sessions of volume and volatility. Compare account sizes and execution shocks.
- Reconcile positions, cash, commissions and slippage. Compare the strategy with its eligible equal-weight basket.
- Export paired return tests, bootstrap estimates, crisis coverage and stress scenarios. Supply the random seed and sample counts explicitly.
- The capacity study estimates costs. It does not impose a participation limit or guarantee that orders can fill.

## 0.15.0 - 2026-12-26

### Quarterly statements and historical availability
- Replay versioned USD quarterly reports for several companies. Select only receipts strictly before each UTC session date.
- Recalculate trailing measures after amendments. Preserve missing quarters, stale values and unavailable ratios as missing.
- Add optional FMP and EODHD capture for filing-lag research. Check inputs before requesting data.
- Support 24 quarterly statement fields, 14 built-in measures and historical market capitalization. Keep unavailable values missing.
- Adjust EODHD prices for splits and retain the original date of each weekly market value.

### Cross-sectional ranking and factor research
- Winsorize extreme observations, calculate percentile ranks or z-scores and combine measures across companies on each decision date.
- Apply dated membership before ranking. Report rank correlations and group returns from the next open at each requested horizon.
- Measure sector deviations and quantile returns.

### Nine fundamental strategies and notebooks
- Define selection and sizing in each strategy. W42 also supports z-scores.
- Add W42 quality, W43 value, W44 quality plus value, W45 fundamental momentum and W46 quality plus price momentum.
- Compare each portfolio with a separate eligible equal-weight run. Record filing selection, scores, fills and account values.
- Add W47–W50 for fixed limits, financial improvement, sequential selection and price confirmation. Allow variable basket sizes and cash-only decisions.
- Include nine source notebooks. Test inputs are synthetic. The fixed universe and current statement versions limit historical conclusions.

### Rebalance execution
- End a rebalance after a filled retry. An earlier rejection no longer causes repeated trades after the target batch fills.

## 0.14.0 - 2026-12-22

### Research tools
- Reconcile net returns to cash, market exposure, timing, selection, sizing, costs, and residual.
- Count marked loss sessions for executed long and short equity positions.
- Estimate a daily active-return interval and a two-sided block-bootstrap p-value.
- Replay observed and random entry signals with the same strategy rules.
- Compare opening equity exposure with a market and cash reference.
- Accrue interest on eligible equity cash across execution modes.
- Preserve share quantities during drawdown cooldowns at every cash rate, including zero.

### Research toolkit
- Include initial wealth in full-path drawdowns. Crisis windows still start at the first close.
- Compare crisis returns only when both series cover the same sessions. Report empty coverage in W37.
- Reject repeated trial IDs within a split and records from a different run, fold or metric.
- Correct p-values for a family of strategy variants with the Romano-Wolf stepdown.
- Rank a strategy, or a whole parameter search, against a Monte Carlo permutation null.
- Resample a return path with the stationary block bootstrap for drawdown and loss ranges.
- Compare in-sample and out-of-sample parameter surfaces for plateau or spike behavior.
- Match FIFO round trips with MAE and MFE measured only after the fill (`fill_at` is required with prices).
- Report return, drawdown, Sharpe ratio and beta in named crisis windows; the period table ships as package data.
- Estimate least-squares factor betas, alpha and per-period factor contributions.
- Measure long and short exposure, dollar turnover and volume participation.
- Measure Amihud illiquidity, average daily range and zero-return days.
- Apply historical windows and additive or multiplicative stress shocks; a multiplicative series shock compounds as (1 + r)(1 + s) - 1.
- Random paths in these modules take an explicit integer seed; none has a default seed, and `None` is rejected.

### Examples
- Add W27-W31: one runnable example for each research check, with sample or local prices.
- Add W32-W41: one runnable example for each research toolkit module, with sample or local prices.

## 0.13.1 - 2026-11-04

### Added
- Add the optional `backtester.observations` extension for single-instrument
  availability alignment and automatic input hashes and decision provenance.
- Add W26, a short Adanos sentiment strategy with explicit universe, dates and
  freshness. Its default uses native sample prices and an empty observation
  archive. Own archives replay offline. The optional Reddit Stocks adapter is
  adapted from the contribution proposed in [PR #6](https://github.com/QuantJourneyOrg/quantjourney-bt/pull/6).
- Document explicit sentiment capture and adapters for other observation sources
  in `_docs/observations.md`.

## 0.13.0 - 2026-11-01

### Added
- Read daily USD equity observations from CSV, Parquet or a pandas DataFrame without Cloud credentials.
- Add local input launcher options and an explicit, strategy-controlled universe and period override.
- Add `_local/` download and DataFrame helpers. Generated Yahoo price snapshots remain outside Git.

### Changed
- Keep local reports offline, including benchmark lookup and input metadata.
- Assemble indicators in one batch and split large allocation legends across columns.
- Keep Cloud credential failures fatal in the launcher when a strategy selects its own input.

## 0.12.5 - 2026-09-17

### Added
- Added a typed `BacktesterAccessError` for the exact hosted-product denial,
  preserving the request ID and stable API error code for support.

### Changed
- Repository launchers now render a concise `Backtester access required`
  panel with the exact `product:backtester` and `feature:backtester` grants and
  the account URL, without a duplicate error or Python traceback.

## 0.12.4 - 2026-07-21

### Changed
- Deferred optional reporting and plotting imports until their public exports
  are requested, removing their startup cost from lightweight backtests.
- Pre-aligned simulator OHLCV data as NumPy arrays and preallocated ledger
  history while preserving execution callbacks and accounting results.
- Cached immutable contract specifications, vectorized inverse-volatility
  estimation, reduced risk-parity pandas indexing, and reused rolling
  portfolio returns for tracking-error checks.

## 0.12.3 - 2026-07-19

### Added
- Added a cross-platform strategy-process boundary that renders rejected
  `/bt/prepare` configurations in a yellow `Configuration needs attention`
  panel with the affected field and a concrete correction.

### Changed
- Repository launchers now stop invalid configurations before execution
  without a duplicate generic market-data error or traceback. Debug logging
  retains the technical endpoint, status, error code and request ID.

## 0.12.2 - 2026-07-19

### Added
- Added `PrepareValidationError` for structured `/bt/prepare` validation
  failures, including the affected field, stable code, actionable message,
  correction hint, request ID and API error code.

### Changed
- Market-data preparation now preserves safe RFC 7807 field diagnostics from
  qj-api instead of reducing configuration failures to a generic HTTP 422.

## 0.12.1 - 2026-07-18

### Added
- Added `deflated_sharpe_method` to serialized walk-forward results so each
  reported probability carries its statistical construction.

### Changed
- Walk-forward trial objectives pooled across chronological folds are now
  labelled `pooled_walk_forward_dsr_style`, rather than canonical DSR for one
  common trial population.
- An N=1 Sharpe probability is labelled `probabilistic_sharpe_n1`, making clear
  that multiple-testing deflation has vanished and the statistic is PSR.

## 0.12.0 - 2026-07-18

### Added
- Added `extra_pre_oos_purge_pct`, an honestly named percentage extension of
  the exclusion immediately before each OOS window. The historical
  `embargo_pct` input remains a compatibility alias for 0.12.x and does not
  claim classical post-test embargo semantics.
- Added `rank_stability_trials` and
  `walk_forward_top_k_rank_failure_rate` for the rolling top-K OOS rank
  diagnostic, plus deprecated read aliases for the former `pbo_*` names.
- Added `dsr_effective_n_trials` and result fields that report both the raw
  finite completed-trial count and the effective trial count used by DSR.

### Changed
- Renamed the rolling top-K rank diagnostic so it is no longer presented as
  canonical CSCV PBO. Canonical PBO requires a complete configuration matrix
  and symmetric CSCV combinations; no CSCV threshold is applied to this
  rolling sensitivity metric.
- Documented the raw completed-trial count as a conservative DSR approximation
  when dependence between parameter variants is not estimated.

### Fixed
- Per-fold refit examples now propagate the runner's ISO `train_start` and
  `oos_end` values into each strategy's `backtest_period`.
- Per-fold refits and top-K candidate reruns now fail closed when returned NAV
  is undated, contains `NaT`, or escapes the requested fold date bounds.
- Corrected public documentation that previously described the percentage
  pre-OOS purge extension as classical post-test embargo.

## 0.11.0 - 2026-07-18

### Added
- Added `volume_lookback` and `expected_open_volume_fraction` controls for
  forecasting the liquidity available to fills at the open from lagged data.

### Changed
- Fast-weight costs, implied quantities, positions and NAV now share one
  recursive post-cost capital path. Costed quantity deltas reconcile with
  reported position changes instead of being scaled from a separate gross NAV.
- `min_trade_value` is a cost-materiality threshold: sub-threshold implied
  trades remain visible in the quantity and notional audit while incurring no
  modeled cost.

### Fixed
- Opening fills no longer expose the current bar's later high, low or close to
  range-sensitive slippage models.
- Opening participation caps now use lagged observed volume rather than the
  completed current bar's future full-day volume, and fail closed when no
  lagged observation exists.

## 0.10.2 - 2026-07-18

### Added
- Added native Windows repository support through `strategy.bat`, backed by the
  same cross-platform Python launcher used by `strategy.sh`.
- Added `WINDOWS.md`, automatic non-executing `.env` loading, and Windows CI
  coverage for listing and import-checking strategies.

### Fixed
- Preserved long and short directions when applying pure inverse-volatility
  weighting to active instruments.

## 0.10.1 - 2026-07-11

### Added
- Added `qj-bt data`, an unauthenticated public data-catalog CLI.
- Added an optional terminal browser with Rich tables and keyboard navigation.
- Added deterministic `overview`, `sources`, `granularities`, `datasets`,
  `asset-classes`, `universes`, `example-symbols`, and `all` commands.
- Added `--json` output for scripts, agents, and automation.
- Added `RebalancePolicy(calendar_dates=...)` for explicit rebalance timestamps
  alongside frequency-based schedules.
- Added a public six-engine benchmark harness under `compare/native/`: five
  strategies implemented natively in QJ, VectorBT, pmorissette/bt, Zipline,
  Backtrader and QuantConnect LEAN, with an invariant-gated runner and a QJ
  adapter that runs on this package. The harness is repository-only and is not
  included in the wheel.

### Changed
- Interactive browsing is enabled only for terminal sessions; non-interactive
  calls return the catalog overview without prompting.
- Public catalog requests do not require, read, or transmit an API key.
- Catalog output identifies symbols derived from example universes as example
  symbols rather than an exhaustive list of available instruments.
- Registered the `qj-bt` console entry point and updated the locked dependency
  set and public release manifest.
- Weight-mode accounting runs on a vectorized path. Results are unchanged and
  were verified bit-identical across the full benchmark suite.
- Position-limit risk checks skip rows where no limit can bind.

### Fixed
- Extended release verification to validate the exact console entry point in
  wheel and source-distribution artifacts.
- Added coverage for metadata normalization, fallback data, terminal and
  non-terminal behavior, JSON output, errors, and release artifacts.
- Start-anchored rebalance frequencies (`MS`, `QS`, `YS`, ...) snap forward to
  the next trading session instead of backward into the prior period.

## 0.10.0 - 2026-07-10

### Added
- Added the shared execution simulator, contract-aware portfolio ledger,
  portfolio-of-strategies book, and pre-trade risk controls to the explicitly
  approved Apache-2.0 public scope.
- Expanded the runnable catalog to 50 examples: 25 weight-based, 20
  order-based, and 5 walk-forward/optimization strategies, including the new
  FX and continuous-futures research examples.
- Added a fail-closed release boundary: local commit/push guards, a reviewed
  source manifest, clean-tag publishing, and exact wheel/sdist verification.

### Fixed
- Rejected unsupported cross-currency FX accounting in core and standalone
  ledger paths instead of treating quote-currency PnL as portfolio currency;
  incomplete or invalid external FX/futures contract metadata now fails closed.
- Standardized strategy storage on `(strategy, field, instrument)`, rejected
  silently misaligned strategy output, and preserved valid all-zero strategies.
- Scoped ETag response caches to one immutable per-request tenant/principal
  snapshot, including during concurrent context changes; cache keys are fully
  opaque and invalidated whenever the security context changes.

### Changed
- Restored the public README and changelog boundary, then documented only the
  approved public runtime and strategy additions.
- Modernized Python 3.11 typing syntax, removed the Ruff backlog, and made full
  lint/format checks blocking.
- Added a locked full-package mypy baseline gate that fails on every
  unreviewed diagnostic change while the existing typing debt is reduced.
- Declared and continuously tests Python 3.11 through 3.14.
- External PyPI artifacts are built only from a clean version-matched tag after
  tests and artifact-manifest checks; local uploads are unsupported.

## 0.9.1 - 2026-07-09

### Changed
- Hardened missing-data accounting with frozen/held semantics so portfolio NAV, risk triggers and reported weights stay consistent through temporary price gaps.
- Normalized timezone alignment before reindexing benchmark and cash-buffer inputs.
- Improved order-mode idempotency and bracket/OCA lifecycle handling.
- Tightened circuit-breaker re-entry, weekly holiday scheduling and PBO failed-candidate handling.

## 0.8.9 - 2026-07-08

### Changed
- Weight-mode accounting now books the full price move across missing-data gaps on the resume bar (matching order-mode economics), and gapped positions are reported at their carried value.
- Honest walk-forward reporting: slice-diagnostics output is labeled in-sample end-to-end, failed folds are reported as failed (not zero Sharpe), verdicts are gated so losing strategies never render green, and the composite Sharpe carries a bootstrap confidence interval.
- Stricter, louder input handling: unknown constructor kwargs raise, execution mode and fill timing are validated, missing OHLC data degrades with a clear warning, inactive configuration knobs warn once per mode, and the tracking-error trigger activates when `benchmark_returns` is provided.
- Re-running a backtest on the same instance is idempotent (execution state resets per run); weekly calendar rebalances snap to the prior trading day on holidays; documentation now spells out the execution-timing contract and calendar-convention sensitivity.

## 0.8.8 - 2026-07-08

### Changed
- Refined same-bar fill priority for OCO orders and aligned the tracking-error trigger with the NAV accounting basis.
- Cleaner walk-forward metadata and configuration errors (empty purge windows, overlapping-OOS warning, early CPCV validation).

## 0.8.7 - 2026-07-07

### Changed
- Tightened rebalance and risk-event accounting so daily returns are always booked on the weights actually held, with improved circuit-breaker recovery behavior.
- Hardened order execution around partial fills and edge conditions: trailing-stop activation, OCO and bracket lifecycle, bar-expiry counting, stop-limit trigger bounds, and volume-cap handling with incomplete data.
- More robust input validation across sizing, weights and configuration (non-finite prices and volumes, cash-buffer types, rebalance frequency and holiday scheduling).
- Protective `stop_loss()`/`take_profit()` exits now link as an OCO pair automatically.
- Walk-forward upgrades: more reliable optimizer execution with loud failure reporting, `direction="minimize"` support, deflated Sharpe aligned with Bailey & López de Prado (2014), and honest availability reporting for overfitting statistics (`pbo_trials` opt-in).

## 0.8.6 - 2026-07-06

### Added
- Added explicit walk-forward mode reporting in logs, summaries and archived metadata: `slice_diagnostics` for fast NAV-slice diagnostics and `per_fold_refit` when a fold-local `backtester_factory` reruns the strategy.
- Added `QJ_WF_MODE=per_fold_refit` support to WF01-WF03 examples, with optional `QJ_WF_REPORT_PACKET=1` report/plot packet generation.

### Changed
- Deduplicated the walk-forward slice-diagnostics warning so it appears once per result instead of once per fold.
- Clarified README and strategy-catalog language around walk-forward diagnostics, per-fold refit cost, and optimization workflow interpretation.

## 0.8.5 - 2026-07-04

### Fixed
- Fixed order-mode trade recording so fill metadata from the execution engine (`slippage`, theoretical price and fill status) is accepted by the blotter and preserved in trade artifacts.
- Hardened the 30-minute intraday stop-breakout example against sparse provider bars by skipping invalid NAV, price and breakout-reference observations before sizing orders.

## 0.8.4 - 2026-07-04

### Added
- Added a deterministic bundled sample-data path for `example_weights_01_sma_daily` via `./strategy.sh example_weights_01_sma_daily --sample-data`, allowing a reproducible demo without API credentials.

## 0.8.3 - 2026-07-04

### Added
- Grew the example strategy suite to 45. Added 10 weight-based templates: long/short pairs trading with a ratio z-score and with a rolling OLS hedge-ratio spread; dollar-neutral cross-sectional momentum and short-term reversal; volatility-targeted trend and momentum baskets; risk-parity (equal risk contribution) standalone and chained with a per-position cap; Bollinger Band mean reversion; and MACD trend.
- Added a per-folder strategy catalog (`strategies/README.md`) that links each example's source and, where published, its results page, and embedded a summary catalog in the main README.
- Attached the risk-overlay modules (volatility targeting, risk parity, position limits, chained overlays) to runnable examples via the `risk_model=` hook.

## 0.8.2 - 2026-07-04

### Added
- Expanded the example strategy suite to 35 runnable templates: 12 weight-based, 18 order-based, and 5 walk-forward / optimization examples.
- Added an intraday timeframe grid so a single engine spans minute-to-hour cadences: `example_weights_08_intraday_1m_ema_scalp` (1m EMA scalp), `example_orders_15_intraday_5m_bracket_reversion` (5m bracket reversion), `example_orders_16_intraday_30m_stop_breakout` (30m stop breakout), and `example_weights_09_intraday_1h_sma_trend` (1h SMA trend).
- Added rebalance-focused templates that exercise the full policy stack: `example_weights_10_monthly_circuit_breaker` (drawdown circuit breaker + cooldown), `example_weights_11_quarterly_te_cost_gate` (tracking-error trigger + turnover budget), and `example_weights_12_daily_partial_drift` (partial drift-band rebalance).
- Added event-driven order-mode rotation templates: `example_orders_17_monthly_rotation_orders` (calendar rebalance expressed as orders) and `example_orders_18_signal_change_rotation_orders` (trade only on trend-signal flips).
- Added dedicated walk-forward and optimization examples: rolling, expanding, and anchored walk-forward (`example_wf_01`–`example_wf_03`), exhaustive grid search (`example_wf_04`), and Optuna TPE search with out-of-sample validation (`example_wf_05`).
- Surfaced walk-forward traffic-light interpretation (overfit ratio, efficiency, Sharpe decay) directly in the walk-forward examples.

### Changed
- Refreshed public documentation: rewrote the README around what the engine does, why it is reproducible, how to run it, and example report output; removed fixed strategy-count language so the suite can grow without stale numbers.
- Aligned every example strategy configuration with the verified `RebalancePolicy` fields (`drift_threshold`, `tracking_error_threshold`, `max_drawdown_trigger`, `max_annual_turnover`, `partial_rebalance`, `rebalance_on_signal_change`).
- Reworked the packaging smoke tests to check tracked files rather than a fixed strategy count, so new untracked example strategies no longer break local test runs.

### Fixed
- Preserved intraday NaN gaps in `Universe.returns` and `Universe.log_returns` using `pct_change(fill_method=None)`, so halted or illiquid intraday bars are excluded from allocation instead of being counted as 0% return observations.
- Seeded only the first available bar per instrument to a defined return, keeping pre-listing and post-halt gaps as unavailable rather than synthetic zeros.

## 0.8.1 - 2026-07-04

### Added
- Added `granularity` normalization for API-backed backtests, including yfinance historical intraday values such as `1m`, `5m`, `15m`, `30m`, and `1h`.
- Added `example_weights_07_intraday_rsi_15m.py`, a simple RSI strategy using `granularity="15m"`.
- Added true walk-forward refit hooks via fold-local `backtester_factory`/optimizer support.
- Added date/time-aware x-axis labels for intraday time-series plots.
- Added a per-fold "slice diagnostics" warning so walk-forward runs without a refit factory are labeled honestly rather than reported as true out-of-sample.

### Fixed
- Fixed order-mode contract accounting so cash, NAV, position values, weights, and trade value use `ContractSpec` multipliers and lot sizes.
- Fixed order-mode commission notional to use `ContractSpec` multipliers and lot sizes, aligning bps/max-pct fees with contract-aware NAV and PnL.
- Fixed limit and stop-limit execution semantics so slippage never fills worse than the limit price.
- Fixed partial-fill commissions so per-order minimums, caps, and tiers are applied cumulatively to the parent order.
- Fixed reporting-frequency resampling so the first reporting bucket keeps its actual return instead of a synthetic zero.
- Fixed Sharpe, volatility, and Sortino calculations to use metric returns that exclude the synthetic day-0 zero.
- Fixed position-limit redistribution to iteratively enforce `max_weight` after redistributing capped excess.
- Fixed partial rebalance and tax-aware rebalance normalization so frozen positions are not moved by the traded sleeve.
- Fixed benchmark return handling to prefer adjusted total-return sources and warn on ambiguous raw-close or missing-day alignment.
- Fixed dollar valuation semantics to use raw close prices for exposure, turnover, and dollar PnL, with bounded forward-fill for stale valuation prices.
- Preserved NaN market-data gaps in `Universe` and weight-mode rebalancing so unavailable instruments are excluded from allocation instead of treated as 0% return assets.

## 0.8.0 - 2026-06-20

### Added
- Added AI Co-Pilot materials for strategy authoring, strategy review, and report interpretation.
- Added explicit NAV accounting identity validation.
- Added per-instrument strategy trace charts combining price, indicators, signal state, realized exposure, and portfolio context.
- Added reporting semantics documentation for FIFO lot matching, exposure path checks, loss-positive risk fields, and execution assumptions.
- Added a reproducibility fingerprint over configuration and input data for auditable research runs.

### Changed
- Hardened instrument analytics contracts: units now mean executed position quantities, and weight-based attribution requires explicit weights.
- Standardized turnover to institutional half-turnover with separate gross weight churn diagnostics.
- Reworked VaR/CVaR outputs to use a loss-positive convention.

## 0.7.0 - 2026-06-12

### Added
- Added reporting-frequency support for daily, weekly, monthly, and quarterly report cadences.
- Added frequency-aware annualization, rolling windows, labels, and table wording.

### Fixed
- Removed hard-coded daily wording from risk and volatility report labels.
- Guarded resampling paths so reporting-frequency changes preserve strategy and benchmark alignment.

## 0.6.0 - 2026-05-30

### Added
- Added website changelog and documentation pages for the QuantJourney Backtester.
- Added architecture diagrams and publishing-oriented documentation.
- Added default QuantJourney plot styling, source stamps, and report metadata.
- Added multiple visual themes for report charts, including terminal, dark, and paper-ready academic styles.

### Changed
- Refined plot readability for cumulative returns, drawdown, rolling risk, rolling beta, rolling alpha, and holdings charts.

## 0.5.0 - 2026-02-01

### Added
- Added anchored, rolling, and expanding walk-forward validation.
- Added grid-search and Optuna optimization integration for strategy parameter studies.
- Added fold-level in-sample/out-of-sample diagnostics and summary metrics.
- Added purge and embargo gaps between train and test windows to reduce information leakage.
- Added overfit-ratio, efficiency, and Sharpe-decay traffic-light interpretation of walk-forward results.

### Changed
- Separated optimizer configuration from strategy configuration so research runs can be reproduced from saved metadata.

## 0.4.2 - 2026-01-10

### Added
- Added cross-engine comparison materials for QuantJourney, vectorbt, Backtrader, Zipline, and QuantConnect-style strategies.
- Added fair-metric comparison helpers for equity curves, timing, drawdown, and return statistics.

### Fixed
- Improved cash handling and signal timing checks for cross-engine benchmark parity.

## 0.4.1 - 2025-12-01

### Added
- Added order-mode strategy examples for market, limit, stop, stop-limit, trailing stop, bracket, and OCO behavior.
- Added trade blotter export paths for execution-mode strategies.

### Fixed
- Tightened same-bar stop/limit execution ordering and volume-participation partial fill behavior.

## 0.4.0 - 2025-10-15

### Added
- Added deterministic order-mode execution simulation.
- Added slippage and commission model interfaces.
- Added initial futures/FX contract specification types for multiplier, lot size, tick size, and margin metadata.

### Changed
- Split target-weight accounting from order-based accounting so strategies can choose the appropriate simulation mode.

## 0.3.0 - 2025-08-15

### Added
- Added portfolio analytics for returns, volatility, drawdowns, rolling statistics, attribution, exposure, and turnover.
- Added dashboard-oriented report artifacts: summary text, JSON metrics, CSV metrics, equity curve CSV, and PNG charts.
- Added benchmark comparison support for common index and ETF references.
- Added crisis-window analysis across predefined historical stress periods.
- Added Monte Carlo block-bootstrap resampling for NAV confidence bands and probability-of-ruin estimates.

### Fixed
- Improved NAV, cash, position, and weight alignment checks.

## 0.2.2 - 2025-06-20

### Added
- Added risk-model hooks for inverse volatility, volatility targeting, risk parity, and position limits.
- Added calendar, drift, signal-change, turnover-gate, and circuit-breaker rebalance policies.
- Added partial rebalance and tax-aware young-lot avoidance options.

### Changed
- Moved rebalance behavior into a dedicated engine so strategy logic stays focused on signals and target weights.

## 0.2.1 - 2025-04-20

### Added
- Added technical indicator configuration for SMA, EMA, RSI, MACD, Bollinger Bands, ATR, and related features.
- Added reusable strategy examples for daily, weekly, monthly, and quarterly research workflows.

### Fixed
- Improved strategy data alignment between indicator frames, signal frames, and target-weight frames.

## 0.2.0 - 2025-03-10

### Added
- Added QuantJourney Cloud API-backed market-data fetch through `/bt/prepare`.
- Added SDK client integration, API-key auth support, and session/dataset identifiers.
- Added local pandas containers for instruments, portfolio data, signals, weights, and positions.

### Changed
- Established the design principle that market data comes from the cloud while strategy computation runs locally.

## 0.1.0 - 2025-02-01

### Added
- Initial QuantJourney Backtester package.
- Added the `Backtester` base class with signal, weight, and position hooks.
- Added local NAV calculation, basic portfolio returns, and strategy summary output.
- Added the first runnable SMA-style strategy skeleton.
