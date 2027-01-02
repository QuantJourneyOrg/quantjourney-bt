Tags: backtester, fundamentals, research, cross-sectional, FMP, EODHD
Created: 2026-12-24
Updated: 2027-01-02
ADRs: ADR-431 (proposed execution and data constraints)
Repos: quantjourney-bt

# Rank companies with quarterly reports

Use version 0.16.0 or later to compare companies on the same decision date.
Each example runs an independent equal-weight reference. The number of selected stocks depends on the rule.
Both portfolios use the same eligible companies, costs and execution rules.

## Run offline

Use the repository source archive for the notebooks and fixtures. Install Python 3.11 or later.
From the project root, install the checkout in a virtual environment.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
export QJ_FUNDAMENTALS_FILE=tests/fixtures/observations/fundamentals.csv
./strategy.sh example_weights_42_cross_sectional_quality --sample-data
./strategy.sh example_weights_43_value --sample-data
./strategy.sh example_weights_44_quality_value --sample-data
./strategy.sh example_weights_45_fundamental_momentum --sample-data
./strategy.sh example_weights_46_quality_price_momentum --sample-data
./strategy.sh example_weights_47_absolute_screen --sample-data
./strategy.sh example_weights_48_fundamental_improvement --sample-data
./strategy.sh example_weights_49_sequential_screen --sample-data
./strategy.sh example_weights_50_trend_confirmation --sample-data
unset QJ_FUNDAMENTALS_FILE
```

On Windows, use PowerShell in the same folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
$env:QJ_FUNDAMENTALS_FILE = "tests/fixtures/observations/fundamentals.csv"
.\strategy.bat example_weights_42_cross_sectional_quality --sample-data
Remove-Item Env:QJ_FUNDAMENTALS_FILE
```

The example fixtures contain invented numbers. The sample price calendar uses weekdays and includes some exchange holidays.
These runs check the code only. Without a statement file, sample mode uses an empty archive and holds cash.
Use a fresh output directory with `--output` to preserve previous runs.

Open `notebooks/W42.ipynb` through `notebooks/W50.ipynb` in Jupyter. Run the cells in order.
For Colab, upload a notebook. Supply the trusted source ZIP when the first cell requests it.
Keep licensed data outside this ZIP. Internet access is necessary for installation.

## Capture FMP data

First check your [FMP plan](https://site.financialmodelingprep.com/pricing-plans) and [usage rights](https://site.financialmodelingprep.com/terms-of-service).
Use the [Stable API documentation](https://site.financialmodelingprep.com/developer/docs) to verify field definitions and history.
Set `FMP_API_KEY` in the process environment through your secret manager. Never enter it in a notebook or command argument.

The following example requests a fixed list and an illustrative date range. Coverage depends on your plan.
Use actual trading sessions for both date boundaries. Use a new destination for each capture.

```bash
.venv/bin/python -m backtester.observations.fmp \
  --output data/fmp --start 2022-01-03 --end 2025-12-31 \
  AAPL ACN ADBE ADI ADP ADSK AKAM AMAT AMD ANET APH GOOGL
unset QJ_FUNDAMENTALS_FILE
./strategy.sh example_weights_44_quality_value --data-file data/fmp/prices.csv
```

Capture uses the `apikey` header. It requests quarterly income, balance sheet and cash flow statements.
It requests daily prices in calendar-year windows. It only requests capitalization if the inputs require it. It retries temporary transport and rate-limit failures.
The adapter saves normalized files only after validation. The files are the local replay cache. Replay needs no API key.
Use a private location. Keep prices, statements, capitalizations, reports and cached provider responses out of Git.

The adapter requires matching fiscal periods and USD across the selected statements.
For each period, it takes the latest filing or acceptance calendar date across them.
It adds two calendar days and uses midnight UTC as the assumed availability time.
A session with exactly that timestamp still cannot use the observation.
The date rule avoids a claim about intraday publication times.

**This is a filing-lag sensitivity study.** The current standardized records can include later revisions.
A date rule cannot recover the original filing. Verify original versions separately before making point-in-time claims.
The capture uses [split-adjusted prices](https://site.financialmodelingprep.com/faqs?code=chart).
It copies close to `adj_close` on this same basis. There is no dividend income or dividend adjustment.
Confirm coverage, quarter definitions and units against filings before interpreting any return.

## Select the data before capture

Each strategy declares its required fields. The provider modules accept raw fields and calculated ratios.
A capture without a field list requests the original eight financial fields and capitalization.
Inspect the catalogue before a request. This example needs no credentials.

```python
from backtester.observations import eodhd, fmp
from strategies.example_weights_42_cross_sectional_quality import Quality

for provider in (fmp, eodhd):
    for category in ("income", "balance", "cash", "market", "ratios"):
        print(category, provider.available_fields(category))
    print(provider.describe_field("gross_margin"))
    print(provider.validate_fields(Quality.required_fields))
```

The catalogue contains 24 statement fields, historical market capitalization and 14 local ratios.
A raw flow covers one quarter. A balance gives the amount on the period end date.
The names for capital expenditure and dividends retain the sign that the source reports.
Check sign conventions before comparisons.
The adapter lists unsupported mappings separately from an account or endpoint failure.
A missing value excludes the company from a ranking that needs that input.
When no company qualifies over the full run, inspect the statement history and the selected fields.
W43, W44, W47 and W49 require historical capitalization. A current market value cannot replace a historical value.

## Capture EODHD data

Check the [EODHD plan](https://eodhd.com/pricing) and your data rights.
Use the secret manager to supply `EOD_API_KEY` to the process.
The public adapter adds the provider token to HTTPS requests. Keep request traces private.
Use US ticker symbols without the exchange suffix. Use a new directory for each capture.

```bash
.venv/bin/python -m backtester.observations.eodhd \
  --output data/eodhd --start 2024-01-02 --end 2025-12-31 \
  AAPL ACN ADBE ADI ADP ADSK AKAM AMAT AMD ANET APH GOOGL
unset QJ_FUNDAMENTALS_FILE
./strategy.sh example_weights_43_value --data-file data/eodhd/prices.csv
```

Use the same strategy with either provider. To select a subset, pass the strategy requirements to the provider.
The next example requests only the statements for W42. It needs no historical market cap.

```python
from datetime import date
from pathlib import Path
from backtester.observations import eodhd, fmp
from strategies.example_weights_42_cross_sectional_quality import Quality

for folder, capture in (("data/quality-fmp", fmp.capture_fmp),
                        ("data/quality-eodhd", eodhd.capture_eodhd)):
    capture(Path(folder), instruments=Quality.symbols,
            start=date(2024, 1, 2), end=date(2025, 12, 31),
            fields=Quality.required_fields)
```

Run only the capture that your plan permits. The module commands also accept a comma-separated `--fields` list.
The provider modules have no connection to the strategy during replay. Local data needs no key.

The [EODHD daily feed](https://eodhd.com/financial-apis/api-for-historical-data-and-volumes) supplies raw prices.
The adapter applies [splits](https://eodhd.com/financial-apis/api-splits-dividends) only to earlier prices.
It keeps split-adjusted volume. It excludes the dividend-adjusted close and dividend cash.
It derives the fiscal quarter from the reported fiscal year-end month. Check companies with changes to that month.
A missing filing date or a filing date on or before the period end excludes that quarter with a warning.
The latest selected filing date plus two calendar days sets the assumed receipt time.
The replay uses only earlier receipts. These date assumptions cannot establish the original statement version.

[EODHD equity market capitalization](https://eodhd.com/financial-apis/historical-market-capitalization-api) has weekly observations from July 2021.
The adapter selects a strictly earlier observation up to ten calendar days old. This is a research assumption.
The CSV retains `observation_date` and `age_days`. An older observation leaves a gap.
The EODHD and FMP adapters can use different share bases. Check splits after the end date before comparing portfolio sizes.

## Supply your own files

Place the following files together. Pass the daily file to `--data-file`.
Override the statement path with `QJ_FUNDAMENTALS_FILE` for another CSV or Parquet file.
Install the existing `parquet` extra for Parquet support.

| File | Required contents |
|---|---|
| `prices.csv` | [Local daily USD equity prices](local-csv.md) for all 12 symbols on every supplied session |
| `fundamentals.csv` | One full statement version per symbol, fiscal quarter and availability timestamp |
| `market_cap.csv` | `date,symbol,market_cap` in USD for each value decision. W43, W44, W47 and W49 require this file. |

The following columns describe the default archive. A selective capture can omit unused amounts.

| Columns | Meaning |
|---|---|
| `symbol,currency,source,synthetic` | Stable ticker for this sample, USD, one source label and one true or false flag |
| `fiscal_year,quarter,data_date` | Four-digit fiscal year, quarter 1–4 and actual fiscal period end |
| `observed_at` | First usable timestamp with a UTC offset. Each revision has a new timestamp. |
| `revenue,operating_income,net_income,operating_cash_flow,free_cash_flow` | Separate quarterly flows in USD. Convert cumulative year-to-date flows before use. |
| `total_assets,total_debt,equity` | USD balances at period end |

Keep the full value of each amount in the same units. Leave unavailable fields blank.
An amendment replaces the full row for its period. It cannot change past selections.
The adapter preserves source filing dates, acceptance fields and capture time as extra columns.
Each decision uses the latest version of each period that arrived strictly before midnight UTC on the session date.
A missing fiscal quarter prevents a four-quarter sum. Reports older than 180 days from period end expire.
Missing capitalization stays missing. The ratio uses the value mapped to the decision date. The EODHD rule above specifies the observation lag.

## Strategy rules

The fixed list comes from [W32](../strategies/example_weights_32_multiple_testing.py).
The choice of companies can introduce selection and survivorship bias. The list excludes historical membership changes.
The local loader requires a complete price grid. Do not fill missing listings or delistings with constant prices.

| Example | Selection rule |
|---|---|
| W42 | High operating margin and cash return on assets. Low debt to assets and low accruals. |
| W43 | Earnings, free cash flow and equity divided by market capitalization |
| W44 | Mean of W42 and W43 scores, with a common eligible set |
| W45 | Year-over-year growth in trailing revenue and earnings, plus the change in operating margin |
| W46 | Mean of W42 and the rank of the price return from session t−252 to t−21 |
| W47 | Keep operating margin above 15%, debt to assets below 40% and earnings yield above 5%. |
| W48 | Require positive year-over-year changes in revenue, earnings and operating margin. |
| W49 | Keep the ten highest earnings yields. Then select up to three by cash return on assets. |
| W50 | Require operating margin above 15%, rising earnings and a close above its 200-session mean. |

Sum four consecutive fiscal quarters for each flow. Divide operating income by revenue for operating margin.
Average total assets at the latest quarter end and four quarters earlier.
Divide operating cash flow by that average for cash return.
Subtract operating cash flow from net income and divide by average assets for accruals.
Use latest total debt divided by latest total assets for leverage.
Nonpositive denominators exclude the ratio. W45 needs eight quarters. W46 needs 252 prior price sessions.

At each quarter end, first exclude companies with incomplete required inputs.
For W42–W46, clip each signed component at the first and 99th percentiles across those companies.
Average the percentile ranks within each group. Tied observations share a rank.
For selection, compare floating scores at 14 significant digits. Resolve ties by ticker. The score archive retains the original precision. Use equal group weights.
The reference holds all eligible names in equal proportions.

Each portfolio starts with USD 100,000. The cash reserve is 5%. W42–W46 and W49 allocate one third of the remaining budget to each of three slots.
Empty slots stay in cash. The engine rounds quantities to shares and applies one basis point of commission and five of slippage.
One basis point is 0.01%. The engine submits orders for the next open.
A purchase can wait for a sale to fill. The executor can submit additional orders to reconcile the same target.
Review actual fills before measuring turnover. No new ranking occurs during these retries.
This study assumes no market impact or volume cap. Test capacity separately.

## Select without a composite score

W47 and W48 apply every condition independently to each stock. Strict inequalities exclude exact threshold values.
W48 needs two consecutive four-quarter periods. W50 checks the current close against a mean that includes that close.
Wait for 200 complete price sessions. Do not select earlier observations or include them in the reference.
These three strategies allocate equal weights to all passing stocks. An empty selection holds cash.
The reference can hold eligible stocks when the strategy holds cash.

W49 requires both measures before either ranking. Only the ten highest earnings yields enter the second ranking.
The reference still uses all eligible stocks. See `shortlisted` in the decision metadata for the intermediate set.
W47 and W49 require historical market capitalization. W48 and W50 can use the statement archive without it.
The four screens do not clip the measurements. In `scores.csv`, one means selected and zero means rejected.
A missing value means the company was ineligible. A missing input file cannot produce valid thresholds.

## Compare a percentile rank with a z-score

Set `score_method = "zscore"` in W42 or use a local subclass. The default method is `"rank"`.
Both methods clip the tails before scoring. Each day uses only companies with all required inputs.
A rank records order. A z-score measures distance from the cross-sectional mean in population standard deviations.
A constant component has no z-score. The utility returns missing values for that component.
Never compute a mean across future dates. Change one scoring assumption at a time.

```python
from pathlib import Path
from strategies.example_weights_42_cross_sectional_quality import Quality
from strategies.fundamentals import run_study

class StandardizedQuality(Quality):
    score_method = "zscore"

# In a notebook, use an existing local capture.
ranked, _ = await run_study(Quality, prices=Path("data/eodhd/prices.csv"))
scaled, _ = await run_study(StandardizedQuality, prices=Path("data/eodhd/prices.csv"))
print(ranked.selection.ne(scaled.selection).any(axis=1))
```

## Inspect the evidence

Open `reports/W42_Quality_SYNTHETIC/` for the first example. The reference folder ends in `_EqualWeight`.

- `run_metadata.json` records the input fingerprint, version changes, date rule, scores' coverage, selections and execution counts.
- `scores.csv` gives the quarterly composite scores.
- `fills.csv` lists actual simulated trades when they occur.
- `comparison.csv` gives daily account values for both runs and the strategy cash balance.
- Local research runs also use the existing report engine for individual dashboards, plots and equity curves.

Compare scores before comparing returns. The nine strategies can use different eligible stocks.
For an investment study, reserve a later period before inspecting scores or returns. Record all rule and cost variants.
Use [multiple testing](../docs/multiple-testing.md) if you select a winner from several trials.
Separate the effect of sector concentration, session coverage and turnover. Report negative results.

## Reuse the components

```python
from pathlib import Path
import pandas as pd

from backtester.observations.fundamentals import FundamentalData
from backtester.research.cross_sectional import rank, top_n

rows = pd.read_csv(Path("tests/fixtures/observations/fundamentals.csv"), dtype=str)
data = FundamentalData.from_dataframe(rows, source="synthetic test fixture", synthetic=True)
dates = pd.to_datetime(["2024-03-29", "2024-06-28"], utc=True)
panel = data.align(dates, sorted(rows.symbol.unique()))
scores = rank(panel["operating_margin"])
print(top_n(scores, 3))
```

Use `FundamentalBacktester` with `fundamental_data=data` to access the same panel through `fundamentals_at(self.universe.dates, decision_date=self.universe.dates[-1])`.
The example runner uses local prices or sample prices. A custom subclass can use the existing authenticated price source.
For a value rule, pass a date-by-symbol DataFrame as `market_cap` to `from_dataframe`.
Use `sector_neutralize` with historical classifications only. Keep `rank_ic` and `quantile_returns` outside signal generation.
They use future returns as outcomes. Never supply these returns as observations.

## Replay membership and evaluate a factor

A membership row describes one version of a security's time in the universe.
Use stable security identifiers for `asset_id`. Include every security in the price grid and the strategy universe.
Resolve changes in tickers and all missing identifiers before the run.
Use ISO dates or midnight UTC timestamps for effective dates. Do not pass numeric date codes.
The local loader requires a price bar for each security on every session, including dates outside its membership.
It cannot replay a panel with incomplete listing histories. Never fill gaps before listing or after delisting.
Use these columns in the membership DataFrame.

| Column | Rule at a session label t, midnight UTC |
|---|---|
| `asset_id` | Stable security identifier in the price grid |
| `effective_from` | Start on this date, inclusive |
| `effective_to` | Exclude this date and all later dates, or leave empty for an open interval |
| `knowledge_from` | Use only a version that you received strictly before t |
| `knowledge_to` | Keep this version through t if its replacement arrived exactly at t. Leave empty for the current version. |

Use timezone-aware receipt times. A correction closes the previous knowledge interval.
Keep both records with their original effective dates. Do not copy the effective date into the receipt field.
For a coverage audit alone, call `membership_mask(history, dates, assets, effective_only=True)`.
This mode uses subsequent history. The strategy runner always requires the knowledge columns.
Membership restricts the comparison group at each decision. A removal between decisions does not force an immediate sale.
An exit still requires a tradable price or a documented settlement. Do not use this filter to simulate a delisting payment.

In a notebook, supply a licensed archive, prices and a DataFrame named `history` with these columns.
Set `Quality.symbols` in a subclass to the exact union of your identifiers.
The example below expects all twelve identifiers from W42.

```python
from pathlib import Path
import pandas as pd
from strategies.example_weights_42_cross_sectional_quality import Quality
from strategies.fundamentals import run_study
from backtester.research.cross_sectional import factor_report

prices = Path("data/quality-eodhd/prices.csv")
model, reference = await run_study(Quality, prices=prices, membership=history)
bars = pd.read_csv(prices)
bars["date"] = pd.to_datetime(bars["date"], utc=True)
def matrix(field):
    return bars.pivot(index="date", columns="symbol", values=field)[model.scores.columns]

outcomes = factor_report(model.scores, matrix("open"), matrix("close"),
                         horizons=(1, 5, 21, 63), groups=3)
print(outcomes[["eligible", "missing_outcomes", "rank_ic", "spread"]])
```

Use a complete session calendar and the same share basis for both price fields.
Run this diagnostic after the simulation. Each holding period starts at the next open and ends at the specified session close.
The rank information coefficient compares scores with later returns by their order.
Group 1 contains the lowest scores. The spread subtracts its mean return from the highest group's mean.
Average ranks keep ties together. A group can be empty. An empty group has no return.
A missing entry or exit for any scored security invalidates the date for that horizon.
The same applies when the security count is less than the group count.
Results exclude costs, portfolio constraints and cash flows. Overlapping periods can share returns.

## Check a quarterly study

Use the source checkout for the strategy classes and data reader.
The three research modules also ship in the Python package.
Use daily USD prices and an archive of dated reports.
Use `listed_study` for the base run if the stocks have different first quote dates.
The loader rejects gaps after the first quote.
Use the same prices and reports for both runs.

The example below assumes that you have run W45 and have its `comparison.csv`.
Set `dataset` to the input directory and `strategy_directory` to the folder with that file.
Use an empty `output_directory`. Supply all three directories as `pathlib.Path` objects.
Use enough history for the training period and at least one test year.

```python
import pandas as pd

from backtester.research.validation import Quarterly, experiments
from strategies.example_weights_45_fundamental_momentum import FundamentalMomentum
from strategies.fundamentals import read_archive

replay = Quarterly(
    FundamentalMomentum,
    read_archive(dataset / "fundamentals.csv"),
    pd.read_csv(dataset / "prices.csv"),
)
settings = {
    "training_years": 5,
    "purge_sessions": 5,
    "holdings": [2, 3, 4],
    "reserves_pct": [0, 5, 10],
    "accounts_usd": [100000, 1000000, 10000000],
}
results = experiments(output_directory, strategy_directory, replay, settings)
```

Include the initial setting and cash reserve in each grid.
For W42 through W46 and W49, use `holdings`.
For W47, use `margin_floor_pct` with the base value 15.
For W48, use `growth_floor_pct` with the base value 0.
For W50, use `trend_sessions` with the base value 200. The maximum is 252 sessions.
These three screens hold all qualifying stocks. The order history leaves the rank empty for binary decisions.
Use integer percentages from 0 to 99. A fully invested account has a zero cash reserve.
The replay checks daily account values against the base run.
Each test year starts a separate account. The linked test returns exclude liquidation costs between accounts.
Use `validation/folds.csv` to check the gap and the selected parameters.
Use `capacity/fills.csv` to inspect participation and cost for each fill.
The model uses the previous 20 sessions for volume and volatility. It does not limit order size to that volume.
Use `backtester.research.analysis` to reconcile the fills and compare the two accounts.
Supply the random seed and sample counts for each comparison.

## Check selection risk

Use daily returns. The cash rate determines the return on cash. The risk-free rate sets the baseline for excess returns.
Check `QJ_RF_RATE_ANNUAL` and the rate passed to [selection diagnostics](multiple-testing.md#selection-diagnostics).
The probabilistic Sharpe ratio tests the fixed rule against a Sharpe ratio of zero.
The deflated Sharpe ratio adjusts the winning rule for selection. It uses the full trial count, including correlated trials.
The two tests use daily skewness and raw kurtosis.

Split the history into eight consecutive blocks. Select four for training and use the other four for testing.
Repeat this calculation for all 70 combinations. Give tied test results their average rank. Give tied training winners equal weight.
Count a test rank at or below the median as an overfit. Exclude partitions with undefined risk or no ranking information.
The fraction of overfits estimates the probability of backtest overfitting. This test uses existing paths. It does not refit a live strategy.
See `validation/selection.csv` for the individual partitions. Use the walk-forward results for chronological tests.

## Membership at execution

From 0.19.0, pass the versioned history to `EquityEvents("raw", membership=history)` for daily equity orders.
Apply the same [membership mask](../backtester/research/cross_sectional.py) before ranking candidates.
The simulator checks the proposed position at fill time. It cannot remove a selection bias introduced earlier.

At session t the effective interval is `effective_from ≤ t < effective_to`.
The knowledge interval is `knowledge_from < t ≤ knowledge_to`. Empty end dates leave the intervals open.
Each asset must match the price universe. Overlapping active rows for one asset raise an error.

When membership lapses, an existing position can shrink or close. It cannot increase or cross zero into the opposite side.
An order rejected for membership does not retry on admission.
An order can remain pending if the price is missing or the available volume is zero.
Membership alone never pays terminal proceeds.
Use a [delisting action](corporate-actions.md#reconcile-a-delisting) when a security settles.

Run this example from the source checkout with development dependencies.
The [membership test](../tests/unit/test_corporate_actions.py) uses a five-session calendar.

```python
import pandas as pd
from backtester.portfolio.corporate_actions import EquityEvents
from tests.unit.test_corporate_actions import dates, replay

history = pd.DataFrame([dict(
    asset_id="AAPL", effective_from=dates[0], effective_to=None,
    knowledge_from=dates[2], knowledge_to=None,
)])
sim, result = replay(EquityEvents("raw", membership=history), {0: 2, 2: 2}, [10] * 5)
assert result.positions.AAPL.tolist() == [0, 0, 0, 2, 2]
```

The first order reaches the open before the record is available.
The second reaches the fourth session, after the strict receipt cutoff. It buys two shares.
This test checks admission. It provides no historical constituent data.

## Membership evidence in 0.23.0

Set `strategy_type="Cross-sectional"` for a cross-sectional model.
The launcher requires `membership`. Use the dated table for raw order execution.
Use `membership="unverified_fixed_universe"` to declare a fixed selection with no historical evidence.
This declaration permits a study. It does not remove selection bias. The research report shows this limitation.
The launcher cannot identify an undeclared custom selection algorithm. Check the eligibility mask before you rank the instruments.

## Bound quarterly statement requests in 0.24.0

The bundled studies request only statements through the last visible session.
The quarterly validation view also enforces its own clock. A later caller date cannot extend that clock.

## Changelog

- 2027-01-02 — Bound quarterly statement requests (0.24.0) — ADR-431.

- 2027-01-02 — Document membership evidence in the local candidate — ADR-431.

- 2026-12-30 — Explain order membership and settlement — 6709812.

- 2026-12-28 — Check selection risk. ADR-431.

- 2026-12-27 — Describe variable-size quarterly screens and their control parameters. ADR-431.

- 2026-12-27 — Describe the local quarterly replay and its checks. ADR-431.

- 2026-12-25 — Document four additional screens and variable basket sizes. ADR-431 (proposed).

- 2026-12-24 — Add membership versions and forward factor diagnostics — ADR-431.

- 2026-12-24 — Add quarterly version replay, five strategies, two provider modules, field selection and a separate reference portfolio — ADR-431.

## Roadmap

- Verify historical constituent archives and explicit terminal payments. There is no target date.
