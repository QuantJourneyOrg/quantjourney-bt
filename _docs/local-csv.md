Tags: backtester, local-data, csv
Created: 2026-10-31
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Run a strategy from local input

The local loader accepts CSV, Parquet and pandas DataFrame input. Local replay needs no QuantJourney Data Gateway key.
Use the repository checkout for the downloader and examples in `_local/`.

## Local input contract

The `local_data` constructor argument accepts a CSV path, a Parquet path, or a pandas DataFrame.
Use `source="local"` with an explicit local input.
The existing `strategy.data` property continues to return prepared instrument data.
The existing `data_csv` argument and `--data-csv` option remain available.
The `--data-file PATH` option accepts CSV and Parquet files.
Its environment setting is `QJ_DATA_FILE`.

An explicit constructor input takes precedence over environment settings.
Keep `local_data=None` when you want to select a file through launcher options.
Two explicit input arguments, or two environment input paths without an explicit input, are an error.
The strategy keeps its `instruments` and `backtest_period` settings by default.
The existing `csv_config=True` shortcut replaces both settings and remains opt-in.
It does not configure a file format.

All local inputs use the same daily equity columns and validation rules below.
The launcher accepts an input configured inside strategy code without credentials.
The Cloud data path continues to require credentials.
The launcher keeps missing credentials fatal in optimization and validation workflows.
Direct Python calls retain their existing relaxed Cloud-fetch behavior.
Local input errors always stop a run.
Batch execution retains its credential check unless a local file is selected through options or the environment.

## 1. Prepare the environment

Use this source checkout, which includes the `--data-file` and `--data-csv` options.
Run the commands from its repository root.
The installed engine can read local data directly through the Python API.

The setup below uses Python 3.12.
Skip setup if this checkout already has a working `.venv` with the required dependencies.
For a checkout without `.venv`, run:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[reports]"
```

On Windows, use Command Prompt:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[reports]"
```

For Parquet, install the optional reader in the same environment:

```bash
python -m pip install -e ".[reports,parquet]"
```

In Windows Command Prompt, use `.venv\Scripts\python.exe` in place of `python`.
CSV and DataFrame input do not require this extra.
The minimum reader version is `pyarrow>=14.0.1`.

Installation needs network access to obtain dependencies.
After installation, CSV execution needs no account, credentials, Data SDK, or network connection.

## Download local observations

The [_local guide](../_local/README.md) documents the fixed company selection and direct Yahoo download.
Install the `data` and `parquet` extras. Then run:

```sh
python _local/download_yfinance.py --output-dir _local/data
```

The output folder must not exist. The script preserves existing snapshots.
Its default start is inclusive. Its `--end-exclusive` argument excludes the given date.
The script validates observations with the existing local-data validator.
It writes CSV, Parquet and per-download JSON together in the new output folder.
The tracked `_local/universe_50.json` contains only the fixed selection and its source.
Generated price files and download metadata remain ignored by Git.

## 2. Run the daily SMA example

Use an existing local CSV that follows the [CSV format](#csv-format).
The command below uses the local Yahoo research snapshot.
This snapshot is not included in a public clone or package.
Replace `_local/data/data_universe_50_yf_10years.csv` with your own CSV path when needed.

```bash
./strategy.sh example_weights_01_sma_daily \
  --data-csv _local/data/data_universe_50_yf_10years.csv \
  --csv-config \
  --output reports/local_csv
```

On Windows, use Command Prompt:

```bat
strategy.bat example_weights_01_sma_daily --data-csv _local\data\data_universe_50_yf_10years.csv --csv-config --output reports\local_csv
```

`--csv-config` selects the file's symbols and date span.
It preserves the strategy's trading rules.
For other strategies, see [Select the input configuration](#select-the-input-configuration).

Wait for the final summary before opening the report.
The run includes chart generation. Pressing Ctrl+C cancels it.
Add `--quiet` to reduce log messages.

## 3. Open the report

Open `reports/local_csv/ExampleWeights01_DailySMATrend/dashboard.html` in a browser.
The same directory contains `summary.json`, `metrics.csv`, `equity_curve.csv`, and `weights.csv`.
To create a separate report, change the `--output` directory.

The authenticated qj-api path and the existing sample mode remain available.

## Configure local input in strategy code

Insert this fragment in an existing daily equity strategy constructor.
Keep its indicators, trading rules, and report settings.

```python
source="local",
local_data="_local/data/data_universe_50_yf_10years.csv",
instruments=["AAPL", "AMZN"],
backtest_period={"start": "2016-10-31", "end": "2026-10-30"},
```

The strategy selects these two symbols from the file.
Other symbols in the file are not part of this run.
No automatic universe replacement is needed.

For Parquet, replace only the input:

```python
local_data="_local/data/data_universe_50_yf_10years.parquet",
```

For a DataFrame, load observations before you construct the strategy:

```python
import pandas as pd

observations = pd.read_csv(
    "_local/data/data_universe_50_yf_10years.csv",
    float_precision="round_trip",
)
```

Then pass `local_data=observations` in the same constructor.
The DataFrame uses the same flat columns as the file.
The constructor copies it, so later caller changes do not change the run's input.

The daily SMA example also accepts `main(local_data=..., csv_config=...)`.
To configure that example in its code, replace the final `asyncio.run(main())` call.
For the full local snapshot demo, use:

```python
asyncio.run(main(
    local_data="_local/data/data_universe_50_yf_10years.parquet",
    csv_config=True,
))
```

This demo shortcut takes all symbols and dates from the file.
For a fixed universe, keep `csv_config=False` and configure `instruments` and `backtest_period` in the constructor.

## From observations to signals

1. [local_data.py](../backtester/local_data.py) reads the input and validates the observations.
   `prepare_local_data` creates price, metric, and parameter tables.
   `prepare_csv_data` remains a compatibility alias.
2. [core.py](../backtester/core.py) uses `_process_market_data` to create `InstrumentData` and `PortfolioData`.
   Price columns identify an instrument and a field, such as close.
3. `_compute_indicators` calculates the configured indicators in parameter tables.
4. The strategy's `_compute_signals` and `_compute_weights` methods create signals and target weights.
   The engine stores them in the strategy tables.

The input contains market observations. The strategy calculates its signals after loading.
Local input validation stays at the file and DataFrame boundary.
The engine's existing table validation remains active.

## Select the input configuration

`--data-file PATH` selects a local daily equity CSV or Parquet file.
The reader detects `.csv` and `.parquet` suffixes without case sensitivity.
Other suffixes are rejected. The legacy `--data-csv` option keeps CSV-only parsing, including suffixless files.
`--csv-config` explicitly replaces the strategy's instrument list and period with the file's contents.
Trading rules, position caps, indicator warm-up, and execution behavior stay unchanged.
Only `example_weights_01_sma_daily` currently opts in to this replacement.
Other examples keep their own symbols and dates. The file must cover them.
The override is rejected for other strategies and for `--all`.
This prevents silent changes to pairs, futures, intraday, and walk-forward configurations.

Strategy authors can set `supports_csv_config = True` after checking that their logic supports an arbitrary equity universe.
Do not enable this declaration for strategies that depend on a specific pair or instrument list.

Python callers can pass `local_data=path_or_dataframe`.
The legacy `data_csv=path` argument remains available.
An opted-in strategy can also use `csv_config=True` with any local input.
The existing `backtest_period` constructor argument remains required.
An explicit keyword argument takes precedence over its environment setting.
The launcher uses `QJ_DATA_FILE`, the legacy `QJ_DATA_CSV`, and `QJ_CSV_CONFIG` in its child process.
These variables can also be set explicitly in the environment.
A CSV setting conflicts with sample mode, including `QJ_SAMPLE_DATA` from `.env`.
Local input errors always fail, even when Cloud fetch errors are configured as nonfatal.

Without `--csv-config`, the requested period must stay inside the file's observed date bounds.
The loader never silently shortens the requested history.
Dates are inclusive. Nontrading dates inside those bounds do not create extra bars.

## CSV format

CSV, Parquet, and DataFrame inputs require these flat columns: `date,symbol,open,high,low,close,adj_close,volume`.
Each row describes one daily session for one USD equity.
For adjusted data, use the same adjustment for all price fields.
`adj_close` must equal `close`, within floating-point round-off.
Dates identify midnight UTC session dates. Symbols are normalized to uppercase.

Reject missing fields, duplicate symbol/date pairs, nonnumeric or nonfinite values,
nonpositive prices, negative volume, and inconsistent OHLC bars.
OHLC means open, high, low, and close.
The loader allows scale-aware floating-point round-off. It never repairs a price.

A complete panel has one row for each selected symbol on every date present in the selected input.
A missing row requires dated membership or a terminal event. The loader does not certify an exchange calendar.
It does not invent bars, backward-fill prices, or obtain missing data from a provider.
Daily CSV mode currently rejects other intervals, non-USD accounting, and known non-equity contract specifications.

## Input calculations and reports

Prices and volume come from the file.
Input returns use adjusted close divided by the previous close, minus one.
Input reference NAV uses adjusted close divided by the first close.
Input volatility uses a trailing 20-observation standard deviation, with at least two returns.
Input drawdown uses reference NAV divided by its running maximum, minus one.
Input daily P&L is the change in reference NAV. These are input calculations, not strategy results.

Initial units and transaction costs are zero because no trades have executed yet.
Initial portfolio NAV is a unit cash reference, scaled to initial capital by the existing engine.
Activity and session flags identify observed bars. Eligibility requires dated membership and a price.
Unknown exchange, day type, and forecasts stay missing.
The existing execution path computes strategy NAV, costs, positions, and reports.

Run metadata records the file name, SHA-256 checksum, selected symbols, requested dates, actual dates, and override choice.
For files, the checksum identifies the same bytes that the loader parsed.
For a DataFrame, `sha256_basis=dataframe-selected-prices-csv-v1` identifies a snapshot of the selected validated prices.
The snapshot sorts columns, uses UTC dates, and writes 17 significant digits.
It is not a checksum of an original file. Its `file_name` is null.
A benchmark can use a matching series already in the local data.
If that series is absent, its comparison is unavailable. There is no provider fallback.

## Yahoo research snapshot

The local CSV has the owner-requested name `data_universe_50_yf_10years.csv`.
The company-description file is `data-universe_50_yf_10years.json`.
The same observations are available locally as `data_universe_50_yf_10years.parquet`.
`_local/data_universe_50_yf_10years.py` creates a DataFrame from CSV or Parquet.
The JSON records the Parquet checksum and DataFrame loader.
That JSON records company names, source, selection rule, exclusions, coverage, and checksum.
The different name stems are intentional.

The download uses Yahoo `auto_adjust=True` for all OHLC fields.
Its adjusted close is also saved as `adj_close`. Volume keeps the Yahoo value.
Adjusted history can change with the download date.
Adjusted-price execution is a research approximation, not a cash-dividend ledger.
Per-share commissions and volume-participation assumptions can differ from historical unadjusted execution.

The fixed selection uses current companies with sufficient history.
It has survivorship bias and does not represent historical index membership.
Public redistribution rights for the downloaded data are not verified.
Downloaded files under `_local/` are ignored by Git. The `_local/` examples are checkout files and are excluded from distributions.

## Verification status

CSV, Parquet, and DataFrame runs completed in the public sandbox on 2026-10-31.
Each run used the same explicit 50-company universe and dates, with `csv_config=False`.
Network access was denied, and QuantJourney credentials were absent.
All three runs completed at 300 DPI without warnings under standard Python warning settings.
Their equity and weight CSV files were byte-identical to the previous verified CSV run.
Each report retained 21 plot files and the separate equity-curve preview.
The Parquet observations matched the source CSV exactly.
The DataFrame had 125,700 rows and eight columns before preparation.
These checks establish format consistency. They do not validate an investment thesis.

The sandbox-only strategy preset uses local CSV by default.
It keeps its universe and dates explicit.
The public and private repository examples retain their existing defaults.

On 2026-10-31, the daily SMA example completed on the local 50-company Yahoo CSV.
The isolated run used strict reporting, no QuantJourney credentials, and denied network access.
The input checksum matched the dataset description. All 50 symbols had nonzero allocations during the run.
The report contains 2,514 equity observations and local HTML, CSV, JSON, and PNG files.
The configured SPY benchmark was absent. The chart did not substitute another instrument.
These checks establish execution and input consistency, not investment performance validity.

## Validate a multi-asset weight account

Use `weight_windows` in `backtester.research.validation` with a factory that returns a new strategy for each date range and setting.
Use only earlier dates to select a setting. Start each annual replay with earlier prices and score only the test dates.
The replay keeps the simulated positions from this warmup. It does not carry the account between years.
Use `weight_diagnostics` with aligned daily SPY prices to check contributions against changes in account value.
The capacity table compares implied trade values with average dollar volume over the previous 20 sessions.
It estimates the cost of the same trades at different sizes. It does not model actual order fills.

## Check ETF orders

Keep the original return series with distributions. Run a second weight model on split-adjusted prices without distributions.
Use these same prices for next-open orders. Charge one basis point per side. One basis point is 0.01 percent.
Compare these two price-only accounts to isolate the change in execution.
The order account can reject orders that require more cash than the account holds.
Inspect the rejection reasons before you compare returns.

Use the previous 20 sessions to estimate volume and volatility for each instrument.
Repeat the simulation for each account size. Increase volatility, reduce volume and increase fees in separate runs.
The model estimates price impact. It does not guarantee that the market can fill the order.

## Check a 0.17.2 replay

Keep the input order for simultaneous instructions. The engine executes opening events before intraday and closing events.
Within an event, the existing order type priority applies first. Submission order breaks ties across all instruments.
An order cannot use volume that an earlier fill consumed.

Read `funding_profile` in the order result or run metadata. The 0.17.2 direct order account had no default margin or gross leverage limit.
In 0.22.0 the `Backtester` default limits margin to account equity. See [order execution](order-execution.md).
Set `PreTradeRisk(max_margin_utilization=1.0, max_gross_leverage=1.0, allow_short=False)` for a long-only limit on both measures.
Margin depends on the instrument contract. The simulator charges debit interest and short fees only when you supply [financing terms](financing.md).

Use `compute_advanced_turnover()` for trades. Use `compute_half_weight_change()` to include drift.
The old `compute_turnover()` method returns half the absolute weight change and issues a deprecation warning.

With constant returns, the Sharpe ratio is undefined. The Python calculation returns NaN.
The walk-forward JSON shows null. The account history keeps all valid dates.
The optimizer excludes undefined scores. If all trials fail, there is no winning parameter set.
The bootstrap excludes draws with constant returns. If no valid draw remains, there is no interval.

Set `risk_free_rate` as an annual fraction. An explicit zero takes precedence over `QJ_RF_RATE_ANNUAL`.
The default is zero if neither value exists. The engine divides the rate by the number of periods per year.
This rate affects the performance comparison. Only `cash_yield_annual` credits interest to available cash.

Read `oos_aggregation` before using walk-forward results. The engine averages returns on shared dates for `synthetic_overlap_mean`.
For `concatenated_windows`, each date occurs once. Neither calculation transfers positions or cash between windows.

## Migrate a local study from 0.16.0

Keep the previous output and the exact input files. Save each new run in a separate directory.
Compare the same instruments, dates, signal prices, return prices and fees first.
Record the source revision, any local changes, the lockfile and the input file checksums.
A version string alone cannot identify a local build.

### Check the event sequence

A signal at the close can first cause a trade on the next bar.
With `fill_at="open"`, supply the observed open. A missing open prevents the market fill.
An earlier mark can value a holding. It cannot supply an execution price.
The simulator processes opening trades before later price triggers.
Daily bars do not show the actual sequence of all price changes within a session.
Use the trading feature helper only inside a valid event. Direct access to a complete data frame needs a separate timing check.

### Compare funding policies

The default `funding_policy="conservative"` can reject a purchase before a planned sale executes.
Use `weight_execution="orders"` and `funding_policy="staged"` for a separate long-only test.
The staged policy waits for sale proceeds. It sizes the next purchases with the available cash.
Cash reserves, commissions and whole lots can reduce quantities. Opening gaps can still prevent a fill.
Use `min_trade_value` to test a minimum trade. Keep the zero threshold for the control run.
Count delayed requests, smaller quantities and rejected orders separately. A retry can repeat an earlier request.
This policy does not supply a broker settlement calendar or a margin loan.

W02 and W05 keep the amount above each position limit in cash. The reserve then reduces the invested amount.
A redistribution rule changes this allocation. Record it as a different case.
Keep cash interest separate from the rate used to measure excess returns.

### Read the updated measurements

Net asset value (NAV) is the value of the account after liabilities.
For each day, divide gross traded value by twice the NAV before the first trade.
Average these ratios across all sessions, including days without trades. Multiply by the number of sessions per year.
The initial purchase counts. Fast weights use implied trades. Order accounts use booked trades.
Weight changes alone can include passive drift. Keep that measure separate.
The recovery factor divides net profit by the largest monetary loss from a previous peak.
Calmar uses annual growth and the largest percentage drawdown.

Use `rolling_rank_failure_rate` for the rolling comparison. Update consumers of the former PBO label.
The probability of backtest overfitting (PBO) requires a separate set of strategy paths and test partitions.
The study report withholds PBO with fewer than ten distinct paths or fewer than 70 valid partitions.
The deflated Sharpe ratio covers only the settings in that study. It excludes other strategies.
Linked test windows restart the portfolio. They omit trades between windows.
The quarterly replay also carries one account through all test years.
For monthly ETF studies, set `continuous` to true in the validation settings for `lookback` or `drift_threshold`.
The continuous test starts in cash. It uses earlier observations to calculate the first signal.
The next year starts with the existing portfolio. The final value includes open positions.
Compare the selected rule with the fixed rule on the same dates.
The difference from linked returns also includes the change in starting positions and subsequent compounding.

## Raw equity order accounts

Start with the [daily simulator example](financing.md#connect-a-daily-order-account).
Check [corporate actions](corporate-actions.md) and [historical membership](cross-sectional.md#membership-at-execution) before the run.
After the run, check [maintenance exits](margin-liquidation.md) for positions that remain open.

Pass raw daily open, high, low and close prices directly to `ExecutionSimulator.run`.
Use unique midnight UTC dates. Set `equity_events=EquityEvents("raw", actions, membership)` on the simulator.
Import `Action` and `EquityEvents` from `backtester.portfolio.corporate_actions`.
Supply the complete event history. The simulator cannot detect adjusted input or missing events.
Use at most one event of each kind per instrument per session. Its announcement must precede the session.
Use Decimal values. Supply new units per old unit for a split. Fractional shares remain in the account.
For a dividend, supply cash per share and a payment session. The prior position determines the claim.
A short position creates a liability. The account value includes unpaid claims. Cash changes on payment.
Splits cancel strategy orders and rescale pending maintenance exits and lagged volumes. Delistings cancel all orders for the security. A delisting settles at the stated proceeds per share.
Use the membership_mask input columns for historical membership. An exit remains possible after removal.
Check eligibility again in the strategy before ranking. Execution checks alone cannot correct selection bias.

For financing, import `Financing` from `backtester.portfolio.financing`.
Pass `financing=Financing(debit_rate, borrow_rates, maintenance)` with explicit Decimal fractions.
Supply a borrow rate for each short instrument. Charges use prior closing balances and calendar days divided by 365.
The maintenance test compares closing equity with gross exposure times the maintenance fraction.
A breach cancels orders and stops strategy decisions. Fill notifications continue. The simulator submits market exits for the next open.
Normal risk and volume checks still apply. Inspect funding_profile for unresolved positions.
Inspect action_book.history and funding_book.history on the simulator for event details.
The model excludes stock availability, recalls, tax and broker tiers. Legacy ledger outputs use floating point.
These options apply only to the daily order simulator. They do not change weight research or the command line.

## Related engine examples

- [Trace an order from decision to settlement](order-execution.md)
- [Convert instrument quantities to exposure](contract-specifications.md)
- [Choose a report frequency and save evidence](reporting.md)

## Local raw prices in 0.22.0

For a raw order account, set `price_basis="raw"`. Supply raw open, high, low and close values.
The `adj_close` column remains mandatory. It can differ from `close` in this mode.
The reference series uses `adj_close`. The order ledger uses raw prices and the declared events.
Check `local_data.price_basis` in the output metadata. The loader cannot verify provider adjustments.

## Dated local data in 0.23.0

For a raw order account, pass a membership table to `Backtester`. Supply the actual prices for each symbol.
The table can have different price dates for different instruments. A symbol must have at least one price in the selected window.
The loader keeps missing marks empty. A missing bar on an expected session can block headline statistics.
Pass a tuple of delisting `Action` objects as `terminal_proceeds`. Each event needs a known time and a settlement date.
Without a membership table, a delisting permits gaps from its settlement date for that symbol only.
The execution engine checks the event time, price basis and proceeds.

## Changelog

- 2027-01-02 — Document dated local data in the local candidate — ADR-431.

- 2027-01-02 — Document local raw prices in the local candidate — ADR-431.

- 2026-12-30 — Link the related engine examples — ADR-431.

- 2026-12-30 — Link the daily simulator example and account checks — ADR-431.

- 2026-12-30 — Document optional raw equity events and financing — ADR-431.

- 2026-12-28 — Explain undefined Sharpe scores in 0.17.2 — ADR-431.

- 2026-12-28 — Explain order priority, funding limits, drift and validation in 0.17.1 — ADR-431.

- 2026-12-28 — Explain local execution, turnover and selection changes in the 0.17.0 candidate — ADR-431.

- 2026-12-28 — Check ETF orders. ADR-431.

- 2026-12-27 — Describe bounded weight replays and their capacity limits. ADR-431.

- 2026-12-27 — Update the source version for quarterly validation. ADR-431.

- 2026-12-26 — Explain the local input and access requirements for 0.15.0. — ADR-431

- 2026-12-22 — Distinguish the local input API from the repository examples in version 0.14.0 — ADR-431.

- 2026-11-01 — Prepare source publication with source-checkout instructions and a separate PyPI 0.12.5 limitation — owner request; candidate commit.

- 2026-11-01 — Add the `_local/` selection, Yahoo downloader and guide; preserve verified snapshot files — owner request; local changes.

- 2026-10-31 — Add local CSV, Parquet, and DataFrame input through one validator; preserve strategy selection and credential errors — commit: — (uncommitted).

- 2026-10-31 — Add setup steps, local CSV commands, and report instructions; move the README example near installation — commit: — (uncommitted).

- 2026-10-31 — Wrap allocation legends without removing labels; verify the complete 300 DPI report — commit: — (uncommitted).

- 2026-10-31 — Batch indicator columns to prevent fragmentation warnings; real equity and weights stay byte-identical — commit: — (uncommitted).

- 2026-10-31 — Add and verify local CSV input and the explicit daily SMA universe option — commit: — (uncommitted candidate).

## Roadmap

- No further release date is set.
