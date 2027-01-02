# QuantJourney Backtester

Backtest technical and fundamental strategies in Python. Rank stocks across a universe, set portfolio weights or simulate individual orders. Test the rules on unseen dates with walk-forward validation.

Source version: **0.23.0**. [Check changes since 0.21.0](_docs/migration.md). [Install the library](#install) or [run W01 offline](#reproducible-demo-without-api-key).
Current PyPI release: [**0.23.0**](https://pypi.org/project/quantjourney-bt/0.23.0/).

For daily equity orders, use raw prices and explicit splits, dividend payments, delisting proceeds and historical membership. You can also set debit interest, short borrow rates and a maintenance margin rule. See [daily equity accounting](_docs/local-csv.md#raw-equity-order-accounts). Supply `equity_events` and `financing` to `Backtester` with `price_basis="raw"` and next-open orders.

Since 0.22.0, the engine charges one basis point by default. Set `cost_profile="zero"` for a zero-cost control.
Both order modes cap margin at account equity by default. Fast short or leveraged targets require `allow_leverage=True`.
See the [migration checklist](_docs/migration.md) before comparing versions.

The repository includes **75 Python examples**. Explore [54 trading strategies](https://backtester.quantjourney.cloud/strategies), 16 research diagnostics and five validation or optimization workflows.
The [nine fundamental strategies](#quarterly-fundamental-strategies) use quarterly reports to screen companies, compare peers and test price confirmation.

[![Python](https://img.shields.io/badge/Python-%3E%3D3.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyPI](https://img.shields.io/pypi/v/quantjourney-bt?color=orange&cacheSeconds=300)](https://pypi.org/project/quantjourney-bt/0.23.0/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey)]()
[![QuantJourney Data Gateway](https://img.shields.io/badge/QuantJourney-Data%20Gateway-1B4F72)](https://api.quantjourney.cloud/)
[![Changelog](https://img.shields.io/badge/Changelog-backtester.quantjourney.cloud-111827)](https://backtester.quantjourney.cloud/changelog)

QuantJourney Backtester turns strategy ideas into auditable research packets:
signals become target weights or explicit orders, orders become simulated fills,
fills update cash and positions, and NAV is reconstructed from portfolio state.

It is designed for researchers who need more than an equity curve: execution
assumptions, costs, slippage, rebalancing rules, crisis behavior, walk-forward
validation, optimization diagnostics, metrics, plots, and run metadata from
one repeatable run.

## Run your first backtest.

Explore a complete Python strategy, change its parameters and inspect the results. No local installation or QuantJourney account required.

[**Run in Google Colab ↗**](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W01.ipynb) · [**Run in Kaggle ↗**](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w01-sma-daily) · [**Explore Interactive Report →**](https://backtester.quantjourney.cloud/strategies/example-weights-01-sma-daily#interactive-report)

Start with W01. Change the position cap and compare the two equity curves.
The notebooks use deterministic sample prices. They do not reproduce the archived market results.
Colab and Kaggle can require sign-in. Enable Internet access for the package installation.

<details>
<summary>Explore all 75 research notebooks</summary>

For W42–W50, run the notebook from the repository root or upload the 0.18.0 source ZIP when Colab prompts you.
A notebook file alone lacks the strategy code and synthetic inputs. See the [fundamental strategy guide](_docs/cross-sectional.md).
For the other notebooks, use the Kaggle link or import the downloaded notebook into your workspace.

| Notebook | Research question | Colab | Kaggle |
| --- | --- | --- | --- |
| [O01](notebooks/O01.ipynb) | When does a moving-average crossover become a market order? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O01.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O01.ipynb) |
| [O02](notebooks/O02.ipynb) | How much should a market order risk? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O02.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-o02-market-rsi-reversion) |
| [O03](notebooks/O03.ipynb) | How much does a passive limit price cost in missed exposure? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O03.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-o03-limit-rsi-dip) |
| [O04](notebooks/O04.ipynb) | Does a limit order catch a pullback or stay unfilled? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O04.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O04.ipynb) |
| [O05](notebooks/O05.ipynb) | Which price bars trigger a breakout entry? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O05.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O05.ipynb) |
| [O06](notebooks/O06.ipynb) | How does a protective stop change market exposure? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O06.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O06.ipynb) |
| [O07](notebooks/O07.ipynb) | When does a breakout trigger without a fill? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O07.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O07.ipynb) |
| [O08](notebooks/O08.ipynb) | What happens if prices move past a stop-limit exit? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O08.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O08.ipynb) |
| [O09](notebooks/O09.ipynb) | How closely does a trailing stop follow a trend? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O09.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O09.ipynb) |
| [O10](notebooks/O10.ipynb) | When does a trailing exit end an RSI recovery? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O10.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O10.ipynb) |
| [O11](notebooks/O11.ipynb) | Can a trailing stop-limit order miss an exit? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O11.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O11.ipynb) |
| [O12](notebooks/O12.ipynb) | How much room does a protective stop need? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O12.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O12.ipynb) |
| [O13](notebooks/O13.ipynb) | Which side of the bracket ends an RSI trade? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O13.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O13.ipynb) |
| [O14](notebooks/O14.ipynb) | What happens to competing entry orders after a fill? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O14.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O14.ipynb) |
| [O15](notebooks/O15.ipynb) | How does the five-minute reversal rule work on sample bars? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O15.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O15.ipynb) |
| [O16](notebooks/O16.ipynb) | How does the thirty-minute breakout rule work on sample bars? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O16.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O16.ipynb) |
| [O17](notebooks/O17.ipynb) | How does monthly rotation translate into ETF orders? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O17.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O17.ipynb) |
| [O18](notebooks/O18.ipynb) | How often do signal changes trigger rotation trades? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O18.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O18.ipynb) |
| [O19](notebooks/O19.ipynb) | How do lot sizes constrain currency momentum trades? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O19.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O19.ipynb) |
| [O20](notebooks/O20.ipynb) | How do contract quantities affect a Donchian breakout? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/O20.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/O20.ipynb) |
| [W01](notebooks/W01.ipynb) | Does a position cap leave too much cash? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W01.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w01-sma-daily) |
| [W02](notebooks/W02.ipynb) | How does a drift band change portfolio exposure? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W02.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w02-monthly-drift-etf) |
| [W03](notebooks/W03.ipynb) | How sensitive is weekly mean reversion to entry timing? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W03.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w03-weekly-rsi-reversion) |
| [W04](notebooks/W04.ipynb) | Should dual momentum rebalance monthly or quarterly? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W04.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w04-dual-momentum) |
| [W05](notebooks/W05.ipynb) | How quickly should inverse volatility weights adapt? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W05.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w05-monthly-inverse-vol) |
| [W06](notebooks/W06.ipynb) | Should defensive rotation wait for the next scheduled trade? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W06.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w06-defensive-rotation) |
| [W07](notebooks/W07.ipynb) | How does the fifteen-minute RSI rule work on sample bars? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W07.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W07.ipynb) |
| [W08](notebooks/W08.ipynb) | How does the one-minute EMA rule work on sample bars? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W08.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W08.ipynb) |
| [W09](notebooks/W09.ipynb) | How does the hourly trend rule work on sample bars? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W09.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W09.ipynb) |
| [W10](notebooks/W10.ipynb) | When does a drawdown circuit breaker help? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W10.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w10-circuit-breaker) |
| [W11](notebooks/W11.ipynb) | How tight should a turnover budget be? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W11.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w11-turnover-budget) |
| [W12](notebooks/W12.ipynb) | How does a daily rebalance change portfolio exposure? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W12.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W12.ipynb) |
| [W13](notebooks/W13.ipynb) | When does a price ratio move far enough to enter a pair? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W13.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W13.ipynb) |
| [W14](notebooks/W14.ipynb) | How stable is a rolling hedge ratio? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W14.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w14-pairs-hedge-ratio) |
| [W15](notebooks/W15.ipynb) | Does faster ranking help a long-short portfolio? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W15.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w15-momentum-ranking) |
| [W16](notebooks/W16.ipynb) | What happens when the portfolio buys recent losers? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W16.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W16.ipynb) |
| [W17](notebooks/W17.ipynb) | Can a volatility target control realized risk? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W17.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w17-vol-target-trend) |
| [W18](notebooks/W18.ipynb) | How does a volatility target scale a momentum basket? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W18.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W18.ipynb) |
| [W19](notebooks/W19.ipynb) | How stable are risk parity allocations? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W19.ipynb) | [Kaggle](https://www.kaggle.com/code/jakubpolec/quantjourney-backtester-w19-risk-parity) |
| [W20](notebooks/W20.ipynb) | What happens when risk parity meets position limits? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W20.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W20.ipynb) |
| [W21](notebooks/W21.ipynb) | How does a Bollinger band identify a reversal? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W21.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W21.ipynb) |
| [W22](notebooks/W22.ipynb) | What happens when the MACD signal changes direction? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W22.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W22.ipynb) |
| [W23](notebooks/W23.ipynb) | How does a currency trend become a portfolio weight? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W23.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W23.ipynb) |
| [W24](notebooks/W24.ipynb) | How does relative momentum rank currency pairs? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W24.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W24.ipynb) |
| [W25](notebooks/W25.ipynb) | How does a trend rule use continuous futures prices? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W25.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W25.ipynb) |
| [W26](notebooks/W26.ipynb) | Does the strategy stay in cash when observations are missing? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W26.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W26.ipynb) |
| [W27](notebooks/W27.ipynb) | How much return comes from uninvested cash? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W27.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W27.ipynb) |
| [W28](notebooks/W28.ipynb) | Is the entry rule better than random timing? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W28.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W28.ipynb) |
| [W29](notebooks/W29.ipynb) | How uncertain is the difference between paired returns? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W29.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W29.ipynb) |
| [W30](notebooks/W30.ipynb) | Which return components explain the portfolio result? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W30.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W30.ipynb) |
| [W31](notebooks/W31.ipynb) | How long does each losing position stay underwater? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W31.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W31.ipynb) |
| [W32](notebooks/W32.ipynb) | Does any momentum rule survive a multiple-testing adjustment? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W32.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W32.ipynb) |
| [W33](notebooks/W33.ipynb) | Does the result survive a permutation test of the search? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W33.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W33.ipynb) |
| [W34](notebooks/W34.ipynb) | How uncertain is the maximum drawdown? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W34.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W34.ipynb) |
| [W35](notebooks/W35.ipynb) | Do nearby parameter choices work across evaluation windows? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W35.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W35.ipynb) |
| [W36](notebooks/W36.ipynb) | How do individual fills combine into round trips? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W36.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W36.ipynb) |
| [W37](notebooks/W37.ipynb) | What changes when a trend filter meets stress? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W37.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W37.ipynb) |
| [W38](notebooks/W38.ipynb) | Which factors explain the observed momentum returns? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W38.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W38.ipynb) |
| [W39](notebooks/W39.ipynb) | How much exposure and turnover does a long-short book produce? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W39.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W39.ipynb) |
| [W40](notebooks/W40.ipynb) | What can price and volume reveal about liquidity? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W40.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W40.ipynb) |
| [W41](notebooks/W41.ipynb) | How do frozen holdings respond to stress scenarios? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W41.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/W41.ipynb) |
| [W42](notebooks/W42.ipynb) | How do debt and accruals change a profitability ranking? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W42.ipynb) + source ZIP | Requires checkout |
| [W43](notebooks/W43.ipynb) | Which stocks look inexpensive against earnings, cash flow and equity? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W43.ipynb) + source ZIP | Requires checkout |
| [W44](notebooks/W44.ipynb) | Does a separate value rank change the quality portfolio? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W44.ipynb) + source ZIP | Requires checkout |
| [W45](notebooks/W45.ipynb) | Which businesses improved against the previous year? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W45.ipynb) + source ZIP | Requires checkout |
| [W46](notebooks/W46.ipynb) | Does price momentum change the quality selection? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W46.ipynb) + source ZIP | Requires checkout |
| [W47](notebooks/W47.ipynb) | Which companies pass all three financial limits? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W47.ipynb) + source ZIP | Requires checkout |
| [W48](notebooks/W48.ipynb) | Which companies grew sales, earnings and operating margin together? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W48.ipynb) + source ZIP | Requires checkout |
| [W49](notebooks/W49.ipynb) | Which high-yield stocks generate the most cash per unit of assets? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W49.ipynb) + source ZIP | Requires checkout |
| [W50](notebooks/W50.ipynb) | Does the price trend confirm profitability and earnings growth? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/W50.ipynb) + source ZIP | Requires checkout |
| [WF01](notebooks/WF01.ipynb) | What survives rolling walk-forward refits? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/WF01.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/WF01.ipynb) |
| [WF02](notebooks/WF02.ipynb) | What happens when the training window expands? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/WF02.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/WF02.ipynb) |
| [WF03](notebooks/WF03.ipynb) | What changes when evaluation uses an anchored window and purge gap? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/WF03.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/WF03.ipynb) |
| [WF04](notebooks/WF04.ipynb) | Which moving-average pair wins the in-sample grid search? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/WF04.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/WF04.ipynb) |
| [WF05](notebooks/WF05.ipynb) | Can a tuned moving average beat a fixed rule on unseen dates? | [Colab](https://colab.research.google.com/github/QuantJourneyOrg/quantjourney-bt/blob/main/notebooks/WF05.ipynb) | [Download](https://raw.githubusercontent.com/QuantJourneyOrg/quantjourney-bt/main/notebooks/WF05.ipynb) |

</details>

[Build trading strategies with your AI coding agent](skills/README.md) · [30 evaluation tasks](skills/README.md#research-tasks-for-coding-agents)

### Free Quant Research & Learning Resources

- **[Quant Interviews](https://quant-interviews.quantjourney.cloud/?utm_source=github&utm_medium=readme&utm_campaign=quantjourney_bt)** — 194 quantitative finance interview questions covering mathematics, statistics, trading systems, and coding. **Download both books as free PDFs.**
- **[QuantJourney Blog](https://quantjourney.substack.com/?utm_source=github&utm_medium=readme&utm_campaign=quantjourney_bt)** — 300+ articles on quantitative finance, systematic strategies, and backtesting. **Subscribe for new research and code.**
- **[Quant Videos](https://www.youtube.com/@QuantJourneywithCode?utm_source=github&utm_medium=readme&utm_campaign=quantjourney_bt)** — Trading strategies, Python implementations, and code walkthroughs on YouTube.

[Subscribe to the monthly Backtester newsletter](https://backtester.quantjourney.cloud/#newsletter-form-hero) for new Python strategies, research and release notes.

<a id="install"></a>

## Installation

Use Python 3.11 or newer in a virtual environment. Install the library from PyPI to use it in your own project.

The fundamental adapters require version 0.15.0 or later. For W42–W50, use the [0.18.0 source checkout](https://github.com/QuantJourneyOrg/quantjourney-bt/tree/v0.18.0) and the editable installation below. The checkout includes the strategy files and synthetic inputs.

```bash
pip install quantjourney-bt
```

See [PyPI](https://pypi.org/project/quantjourney-bt/) for the latest published version and release history.

To update an existing installation, run `python -m pip install --upgrade quantjourney-bt`.
Check the loaded version with `python -c "from backtester.version import __version__; print(__version__)"`.

For the example strategies, notebooks and synthetic data, use the [repository](https://github.com/QuantJourneyOrg/quantjourney-bt).
From the repository root, install the checkout with `python -m pip install -e ".[data,reports,wf]"` in its own virtual environment.

<details>
<summary>Alternative installation and local development</summary>

With `uv`:

```bash
uv pip install quantjourney-bt
```

Optional extras: `pip install "quantjourney-bt[wf]"` or
`uv pip install "quantjourney-bt[data,wf]"` adds Optuna for the
walk-forward optimization examples (WF05); `[data]` adds the yfinance
benchmark fallback.

For local development:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev,data]"
pytest
```

Do not install dependencies into the Homebrew/system Python. Use a virtual
environment; otherwise macOS/Homebrew may raise an
`externally-managed-environment` error and the launcher may miss packages such
as `quantjourney_ti`.

</details>

## Reproducible Demo Without API Key

After installation, clone the repository to get the example strategies and launchers:

```bash
git clone https://github.com/QuantJourneyOrg/quantjourney-bt.git
cd quantjourney-bt

./strategy.sh example_weights_01_sma_daily \
  --sample-data --output /tmp/qj-sample
```

No account or API key is required. The run uses deterministic bundled sample data.
It checks installation and report generation; it does not measure historical strategy performance.

Open `/tmp/qj-sample/ExampleWeights01_DailySMATrend/dashboard.html` in a browser.
The same directory contains `summary.json`, `metrics.csv`, and `equity_curve.csv`.
See [Reports](#reports) for the output file list.

On Windows, use `strategy.bat` and a Windows output path. See [Windows setup](WINDOWS.md).

## Choose a data source

| Input | How to use it | Access |
|---|---|---|
| Bundled sample | Run with `--sample-data` to check the installation. | Offline, no key |
| [Your own market history](#local-data-input) | Pass a CSV or Parquet file with `--data-file`, or a pandas DataFrame in Python. | Offline once the data is available |
| [Yahoo Finance](_local/README.md) | Download data with the repository helper, then replay the file locally. | Internet for the download, no QuantJourney account |
| [QuantJourney Data Gateway](https://api.quantjourney.cloud/) | Request prepared market data with the [launcher](#quick-start). | `QJ_API_KEY` with Backtester access |
| [Quarterly statements](_docs/cross-sectional.md) | Capture with the FMP or EODHD adapter, then replay local files. | `FMP_API_KEY` or `EOD_API_KEY` for capture under your provider plan |

Use the key for the selected service only. The 0.18.0 adapters do not need a QuantJourney account.
Keep provider keys in the process environment and exclude data captures from version control.

## Quarterly fundamental strategies

Start with the reports available before each decision. Choose a rule according to the question you want to test.

| Question | Strategy examples |
|---|---|
| Which companies rank highest among their peers? | [W42 quality](strategies/example_weights_42_cross_sectional_quality.py), [W43 value](strategies/example_weights_43_value.py), [W44 quality and value](strategies/example_weights_44_quality_value.py) |
| How do recent changes in the business or the share price affect the ranking? | [W45 fundamental momentum](strategies/example_weights_45_fundamental_momentum.py), [W46 quality and price momentum](strategies/example_weights_46_quality_price_momentum.py) |
| Which companies pass the rules independently of their peers? | [W47 financial thresholds](strategies/example_weights_47_absolute_screen.py), [W48 year-over-year improvement](strategies/example_weights_48_fundamental_improvement.py) |
| Which companies generate the most cash relative to assets among the ten highest earnings yields? | [W49 sequential screening](strategies/example_weights_49_sequential_screen.py) |
| Does the price trend confirm the financial signals? | [W50 trend confirmation](strategies/example_weights_50_trend_confirmation.py) |

The [fundamental research guide](_docs/cross-sectional.md) covers 24 quarterly statement fields, 14 built-in measures and historical market capitalization.
W42–W46 limit extreme values before ranking companies. W42 also lets you compare percentile ranks with z-scores.
Use [dated membership and factor diagnostics](_docs/cross-sectional.md#replay-membership-and-evaluate-a-factor) to restrict the ranking and check later returns.
Version 0.18.0 includes the financial statement adapters and ranking functions. The examples below also need the strategy files and test fixtures from the repository.

Run this example from the repository root with the project environment active.

```bash
export QJ_FUNDAMENTALS_FILE=tests/fixtures/observations/fundamentals.csv
./strategy.sh example_weights_42_cross_sectional_quality --sample-data
unset QJ_FUNDAMENTALS_FILE
```

Open `reports/W42_Quality_SYNTHETIC/comparison.csv` for the strategy and reference ledgers.
Check `scores.csv`, `fills.csv` and `run_metadata.json` for ranks, execution and selected filing versions.
The test records and sample prices are synthetic. They demonstrate the calculation only.
For licensed data, follow the [FMP and EODHD capture instructions](_docs/cross-sectional.md#capture-fmp-data).
Both workflows measure filing delays on a fixed list of stocks. Later revisions and survivorship can affect the result.

Each strategy contains its universe, required fields, score, allocation and costs.
List the adapter fields before you request any data.

```python
from backtester.observations import eodhd, fmp
from strategies.example_weights_42_cross_sectional_quality import Quality

for provider in (fmp, eodhd):
    print(provider.available_fields())
    print(provider.describe_field("total_debt"))
    print(provider.validate_fields(Quality.required_fields))
```

### Check a quarterly strategy in 0.18.0

Use [quarterly validation](_docs/cross-sectional.md#check-a-quarterly-study) to replay W42–W46 with your own daily equity prices and dated reports.
Check the account against the base run. Compare different holding counts and cash reserves.
For each test year, the engine selects parameters from earlier data.

- [Full research](_docs/research-report.md) compares execution, portfolio risk and parameter trials. Call `await result.research(profile="full")` on a successful run. Use `report.export_json("report.json")` to save the evidence.
- [Risk parity](_docs/risk-management.md#verify-equal-risk-contributions) checks risk shares before it returns an allocation.
- [Validation](backtester/research/validation.py) saves training windows, parameter choices, test returns and order history.
- [Capacity](backtester/research/capacity.py) estimates trading costs for each account size from prior volume and volatility.
- [Analysis](backtester/research/analysis.py) checks fills and portfolio balances and measures uncertainty against a benchmark.

The workflow assumes long positions, quarterly decisions and execution at the next open.
A simulated fill can exceed historical trading volume. Check participation before you interpret a capacity estimate.

<a id="local-data-input-source-checkout"></a>

## Local Data Input

QuantJourney Backtester accepts CSV files, Parquet files and pandas DataFrames.
Install `quantjourney-bt[parquet]` for Parquet support.
The Yahoo downloader and examples in the [_local guide](_local/README.md) require a source checkout.
Run the following commands from the repository root.

```bash
python -m pip install -e ".[data,parquet,reports]"
python _local/download_yfinance.py --output-dir _local/data
```

From the repository root, run the daily SMA example with an existing CSV:

```bash
./strategy.sh example_weights_01_sma_daily \
  --data-file _local/data/data_universe_50_yf_10years.csv \
  --csv-config \
  --output reports/local_csv
```

`--csv-config` explicitly uses the file's symbols and date span. The strategy's trading rules stay unchanged.
Only this example currently opts in to the universe override.
Normal strategies keep their configured instruments and dates.
For Parquet, select a `.parquet` file with `--data-file`.
Python strategies can set `source="local"` and `local_data=path_or_dataframe` in their constructor.
The command uses our local Yahoo snapshot. This file is not included in a public clone or package.
Replace its path with your own CSV path when needed.
See the [CSV format and input rules](_docs/local-csv.md).
No account, API key, Data SDK, or network connection is needed for CSV execution.
Open `reports/local_csv/ExampleWeights01_DailySMATrend/dashboard.html` when the run finishes.

## Published Backtest Report

This chart comes from the published Daily SMA Trend backtest on historical market data.
It is separate from the sample-data demo above.

[![Daily SMA Trend cumulative returns versus SPY](docs/strategy-results/example-weights-01-sma-daily.png)](https://backtester.quantjourney.cloud/strategies/example-weights-01-sma-daily)

[Open the full report](https://backtester.quantjourney.cloud/strategies/example-weights-01-sma-daily)
for the configuration, metrics, logs, and charts.
[View the strategy code](strategies/example_weights_01_sma_daily.py).
Past performance does not predict future results.

## Why It Exists

Most backtests stop at `signal x returns`. That is fast, but it hides the
questions that matter before a strategy can be trusted:

- Was there look-ahead?
- What happened to missing bars?
- How were weights converted into trades?
- Did costs and turnover destroy the edge?
- Did parameters generalize out of sample?
- Which crisis regimes broke the strategy?
- Can the run be reproduced and reviewed later?

QuantJourney Backtester makes these assumptions explicit.

## Two Research Modes

**Weight mode** is for portfolio research: factor portfolios, rotation models,
long/cash strategies, long/short books, risk overlays, volatility targeting,
and scheduled rebalancing.

**Order mode** is for execution-aware research: market, limit, stop, stop-limit,
trailing stop, bracket, and OCO orders with commissions, slippage, volume
participation, fills, positions, cash, NAV, and trade blotters.

Fast weight execution solves transaction costs recursively on one post-cost
capital path: NAV, implied quantities, trade notionals, booked costs and
reported positions reconcile to the same self-financing ledger. Use
`weight_execution="orders"` when discrete fills and cash movements matter.
For fills at the open, range-sensitive slippage sees only the previous
completed bar and volume capacity is forecast from lagged observations; the
engine does not use that day's later high, low, close or full-day volume.

## Engine Contract

```text
Data -> Features -> Signals -> Target Weights / Orders -> Fills -> Positions -> NAV -> Metrics -> Report Packet
```

Each stage is explicit. Data is transformed into features, features drive
signals, signals become either target weights or orders, execution assumptions
turn those decisions into fills, and portfolio state is used to reconstruct NAV,
metrics, plots, and run metadata.

### What you want to do -> what to use

| I want to... | Use |
|---|---|
| Generate long / flat / short or ranking intent | `_compute_signals()` |
| Convert intent into target portfolio exposure | `_compute_weights()` |
| Apply caps, vol targeting, inverse vol, or risk parity | `risk_model=...` |
| Trade only on calendar, drift, signal, or turnover triggers | `RebalancePolicy(...)` |
| Submit market / limit / stop / trailing / bracket / OCO orders | `execution_mode="orders"` + `_compute_orders(...)` |
| Model spread, impact, and commission assumptions | slippage & commission models |
| Validate parameters out of sample | walk-forward / Optuna |

The repository examples and tests demonstrate these engine semantics locally.

## What You Get From One Run

Each local run can produce metrics, plots, equity curves, drawdowns, rolling
risk, optimization evidence, walk-forward results, CSV/JSON artifacts, a static
HTML dashboard, and run metadata. The hosted platform adds the crisis plot pack (crisis numbers are in this package),
interactive dashboards, execution traces, and PDF tear sheets.

## What Stays Local

Your strategy code, signals, portfolio accounting, order simulation, metrics,
plots, generated reports, and run artifacts stay local. CSV input stays offline.
QuantJourney Data Gateway prepares market data on request. The local sample and saved input files work offline.

## What It Is Not

This is not a broker, not a live trading system, not investment advice, and not
a guarantee that a strategy will work out of sample. Some examples intentionally
simplify assumptions such as borrow cost, financing, liquidity and market
impact. Those assumptions are documented so they can be changed, not hidden.

## Example Output

Every run produces a review-ready research packet — equity curves, monthly
returns heatmaps, drawdowns, risk and rolling statistics, and walk-forward /
optimization summaries (see [Reports](#reports) for the exact file list).
A few examples:

**Cumulative returns vs benchmark**

![Cumulative returns vs benchmark](https://backtester.quantjourney.cloud/plots/cumulative_returns.png)

**Monthly returns heatmap**

![Monthly returns heatmap](https://backtester.quantjourney.cloud/plots/monthly_returns_heatmap.png)

**Crisis analysis across historical stress periods** *(hosted platform report pack)*

![Crisis analysis](https://backtester.quantjourney.cloud/plots/crisis_summary.png)

**Walk-forward out-of-sample equity** *(hosted platform report pack)*

![Walk-forward out-of-sample equity](https://backtester.quantjourney.cloud/plots/optuna-real/wf_oos_equity.png)

The first two charts come from the open-source report pack in this repository.
Charts marked *hosted platform report pack* — crisis charts, trade blotters,
execution traces, PDF factsheets, and interactive dashboards — are generated by
the hosted [QuantJourney platform](https://backtester.quantjourney.cloud) on
top of the same engine results. More examples at
[backtester.quantjourney.cloud](https://backtester.quantjourney.cloud).

## qj-bt Data Catalog

Open the optional keyboard-driven browser in an interactive terminal:

```bash
qj-bt data
```

Use deterministic section commands in scripts, CI, or an agent workflow:

```bash
qj-bt data overview
qj-bt data sources
qj-bt data granularities
qj-bt data datasets
qj-bt data asset-classes
qj-bt data universes
qj-bt data example-symbols
qj-bt data sources --json
```

`qj-bt data` uses the public metadata endpoints without reading or transmitting an
API key. When no section is supplied, it opens the interactive browser only when
stdin and stdout are attached to a terminal; otherwise it emits the overview table.
The example-symbol index is illustrative and is not an exhaustive market-data
availability catalog.

## Repository Layout

```text
backtester/               Runtime package imported as backtester
strategies/               Runnable strategy examples
strategy.sh               macOS/Linux strategy launcher
strategy.bat              Windows strategy launcher
strategy.py               Shared cross-platform launcher logic
benchmarks/               Benchmark-suite notes
skills/                   Strategy-authoring skill materials
tests/                    Import, packaging, and report smoke checks
docs/                     Roadmap and supporting documentation
CHANGELOG.md              Release history
```

The public runtime includes the shared execution simulator, contract-aware
portfolio ledger, portfolio-of-strategies book, and pre-trade risk controls.
Hosted data, orchestration, and extended report packs remain outside this
repository; see [Public Scope](docs/public_scope.md).

The `tests/` directory is intentionally kept. It is not required at runtime, but
it gives the package a quick install/import/report safety check before release.

## Documentation

### Engine examples

Run each Python example from the repository root with the development dependencies installed.
The examples use test fixtures or illustrative inputs. They do not report investment performance.

| Area | Task |
|---|---|
| Orders | [Trace an order from decision to settlement](_docs/order-execution.md) |
| Risk | [Check target weights and order limits](_docs/risk-management.md) |
| Accounting | [Reconcile an equity account](_docs/portfolio-accounting.md) |
| Validation | [Interpret chronological walk-forward results](_docs/walk-forward-validation.md) |
| Liquidity | [Estimate the cost and feasibility of a trade](_docs/market-impact.md) |
| Rebalancing | [Separate a rebalance decision from its fill](_docs/rebalancing.md) |
| Costs | [Separate execution price and cash fees](_docs/transaction-costs.md) |
| Portfolios | [Combine strategy accounts in one book](_docs/strategy-book.md) |
| Contracts | [Convert instrument quantities to exposure](_docs/contract-specifications.md) |
| Metrics | [Check performance ratios and turnover](_docs/performance-metrics.md) |
| Research | [Test a completed account and export JSON](_docs/research-report.md) |
| Reports | [Choose a report frequency and save evidence](_docs/reporting.md) |
| Data | [Check the input calendar and price basis](_docs/data-validation.md) |

### Research and daily equity accounts

| Task | Guide | Available from |
|---|---|---|
| Compare alternative test periods | [Combinatorial purged cross-validation](_docs/combinatorial-validation.md) | 0.18.0 |
| Interpret selection risk and withheld PBO | [PSR, DSR and PBO](_docs/multiple-testing.md#selection-diagnostics) | 0.18.0 diagnostics |
| Record successful, failed and rejected trials | [Experiment registry](_docs/experiment-registry.md) | 0.18.0 |
| Verify a saved snapshot | [Audit chain and checkpoints](_docs/research-audit.md) | 0.18.0 |
| Reconcile shares, dividends and delistings | [Corporate actions](_docs/corporate-actions.md) | 0.19.0 |
| Check eligibility before a fill | [Historical membership](_docs/cross-sectional.md#membership-at-execution) | 0.19.0 |
| Calculate interest and borrow fees | [Financing](_docs/financing.md) | 0.20.0 |
| Trace forced exits and open balances | [Maintenance margin](_docs/margin-liquidation.md) | 0.20.0 |

Run the fixture examples from a source checkout with development dependencies.
The accounting examples use the daily Python order simulator.

- [Quarterly fundamentals and cross-sectional research](_docs/cross-sectional.md) - W42–W50, FMP and EODHD capture, input columns and timing.
- [Local data guide](_docs/local-csv.md) - CSV, Parquet, DataFrame, Yahoo downloads and local reports.
- [Romano–Wolf stepdown](_docs/multiple-testing.md) - family-corrected p-values for many strategy variants.
- [Permutation test](_docs/permutation-test.md) - a strategy or a whole search against shifted weights and scrambled prices.
- [Block-bootstrap Monte Carlo](_docs/monte-carlo-bootstrap.md) - drawdown and return ranges from resampled blocks.
- [Parameter robustness](_docs/parameter-robustness.md) - in-sample and out-of-sample parameter surfaces and plateaus.
- [Round trips](_docs/round-trips.md) - FIFO trade matching with MAE and MFE after the fill.
- [Crisis periods](_docs/crisis-analysis.md) - named crisis windows and the bundled period table.
- [Factor attribution](_docs/factor-attribution.md) - least-squares betas, alpha and factor contributions.
- [Exposures and turnover](_docs/exposures-turnover.md) - long and short exposure, dollar turnover and volume participation.
- [Liquidity](_docs/liquidity.md) - Amihud illiquidity, daily range and zero-return days.
- [Stress scenarios](_docs/stress-scenarios.md) - historical windows and additive or multiplicative shocks.
- [Windows setup](WINDOWS.md) - native Windows installation and `strategy.bat` usage without WSL.
- [Roadmap](docs/ROADMAP.md) - direction of travel by theme, without delivery
  dates or ordering commitments.
- [Strategy catalog](strategies/README.md) - runnable examples with source and
  result links.
- [Contributing](CONTRIBUTING.md) - how to add example strategies, fixes, and
  docs (fork, branch, pull request).
- [Performance refactor in 0.12.4](docs/performance-0.12.4.md) - benchmark
  results, implementation details, and parity checks for the faster engine paths.
- [Release process](docs/release.md) - clean-tag publishing and exact artifact
  boundary checks.

## AI Co-Pilot Skills

The `skills/` directory holds guidance packs for AI-assisted research. When you
work with an AI coding assistant, point it at the relevant `SKILL.md` so it
follows the engine's conventions instead of guessing:

| Skill | Use it to |
|---|---|
| [`qj-strategy-ideas`](skills/qj-strategy-ideas/SKILL.md) | Turn an idea into a runnable strategy — weights vs orders, the nearest example, the two-method pattern. |
| [`qj-strategy-author`](skills/qj-strategy-author/SKILL.md) | Write a clean, focused example strategy. |
| [`qj-strategy-reviewer`](skills/qj-strategy-reviewer/SKILL.md) | Review a strategy for look-ahead, exposure, cost realism, and mode fit. |
| [`qj-report-analyst`](skills/qj-report-analyst/SKILL.md) | Read a report and its plots and judge whether the result is trustworthy. |
| [`qj-config-helper`](skills/qj-config-helper/SKILL.md) | Configure the engine — parameters, rebalance policy, risk overlays, granularity. |

For example: when writing a new strategy, open
`skills/qj-strategy-ideas/SKILL.md` and follow the pattern; when reviewing one,
use `skills/qj-strategy-reviewer/SKILL.md`; to make sense of the output, use
`skills/qj-report-analyst/SKILL.md`.

## Quick Start

For a full catalog of all 75 Python examples — each with a one-line
description, source links and available result links — see
[strategies/README.md](strategies/README.md) or the summary below.

List available strategies:

```bash
./strategy.sh --list
```

On Windows use `strategy.bat --list` in Command Prompt or
`.\strategy.bat --list` in PowerShell. See [WINDOWS.md](WINDOWS.md) for the
complete native Windows workflow.

Check one strategy import without credentials or a data call:

```bash
./strategy.sh example_weights_01_sma_daily --check
```

Run a deterministic demo without API credentials:

```bash
./strategy.sh example_weights_01_sma_daily --sample-data --output /tmp/qj-sample
```

Run repository checks:

```bash
pytest -q
```

Use the QuantJourney Data Gateway to request market data after you configure access.

```bash
export QJ_API_KEY="..."
./strategy.sh example_weights_01_sma_daily --output /tmp/qj-reports
```

If market-data preparation rejects the strategy configuration, the launcher
stops before execution and shows a yellow `Configuration needs attention`
panel with the affected field and a suggested fix. Normal runs omit the raw
response and traceback; set `QJ_LOG_LEVEL=DEBUG` when technical request details
are needed.

Run the examples in sequence. Install the `wf` extra for WF05. W42–W50 also need the [fundamental inputs](_docs/cross-sectional.md).

```bash
export QJ_API_KEY="..."
./strategy.sh --all --output ./reports
```

The batch continues after individual failures and writes per-strategy logs plus
a tab-separated summary under `reports/_batch/<timestamp>/`. Use
`./strategy.sh --all --check` to import-check the full catalog without data
calls.

API key auth is preferred for CLI runs. Email/password auth also works; if the
auth service returns an active-session conflict, the launcher retries with
`replace_existing_session=true` by default. Set
`QJ_REPLACE_EXISTING_SESSION=0` if you do not want a CLI run to replace an
existing web session.

Hosted Backtester runs require the account entitlement `product:backtester`
and a restricted API key carrying both `product:backtester` and
`feature:backtester`. If either grant is missing, the launcher stops before
execution and points to [Account and API keys](https://users.quantjourney.cloud)
without printing a Python traceback.

## Strategy Catalog

The 0.18.0 checkout contains **75 Python examples**. The [trading catalogue](https://backtester.quantjourney.cloud/strategies)
lists 54 strategies. The other examples cover 16 research diagnostics and five validation or optimization workflows.
The [full catalog](strategies/README.md) groups all examples by execution mode.

**Weight-based (50)** — target-weight portfolios, market-neutral long/short, and risk overlays:

| # | Strategy | Idea | Code | Results |
|:--|:--|:--|:--|:--|
| W01 | Daily SMA Trend | Hold each sector ETF while SMA(50) > SMA(200); daily rebalance | [source](strategies/example_weights_01_sma_daily.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-01-sma-daily) |
| W02 | Monthly ETF Trend + Drift | SMA(50/200) trend on ETFs; month-end + 5% drift band | [source](strategies/example_weights_02_monthly_drift_etf.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-02-monthly-drift-etf) |
| W03 | Weekly RSI Reversion | Enter RSI(14) < 35, exit RSI > 60; weekly (Fri) | [source](strategies/example_weights_03_weekly_rsi_reversion.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-03-weekly-rsi-reversion) |
| W04 | Quarterly Dual Momentum | Rank ETFs by 12-month return, hold top 2 if positive; quarter-end | [source](strategies/example_weights_04_quarterly_dual_momentum.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-04-quarterly-dual-momentum) |
| W05 | Monthly Inverse Volatility | Size each ETF by inverse 63-day volatility; month-end | [source](strategies/example_weights_05_monthly_inverse_vol.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-05-monthly-inverse-vol) |
| W06 | Signal-Change Defensive Rotation | SPY > SMA(200) -> risk-on ETFs, else defensive; on signal change | [source](strategies/example_weights_06_signal_change_defensive.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-06-signal-change-defensive) |
| W07 | Intraday RSI 15m | Equal-weight basket when RSI oversold; 15-minute bars | [source](strategies/example_weights_07_intraday_rsi_15m.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-07-intraday-rsi-15m) |
| W08 | Intraday EMA Scalp 1m | EMA(9/21) trend/cash; 1-minute bars | [source](strategies/example_weights_08_intraday_1m_ema_scalp.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-08-intraday-1m-ema-scalp) |
| W09 | Intraday SMA Trend 1h | SMA(10/30) trend/cash; hourly bars | [source](strategies/example_weights_09_intraday_1h_sma_trend.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-09-intraday-1h-sma-trend) |
| W10 | Monthly + Circuit Breaker | Monthly ETF trend; flatten on a 15% drawdown + cooldown | [source](strategies/example_weights_10_monthly_circuit_breaker.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-10-monthly-circuit-breaker) |
| W11 | Quarterly TE + Cost Gate | Momentum with tracking-error trigger and turnover budget | [source](strategies/example_weights_11_quarterly_te_cost_gate.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-11-quarterly-te-cost-gate) |
| W12 | Daily Partial Drift | Momentum tilt; trade only names past a 10% drift band | [source](strategies/example_weights_12_daily_partial_drift.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-12-daily-partial-drift) |
| W13 | Pairs Trading (Ratio Z-Score) | Market-neutral KO/PEP on a log-ratio z-score | [source](strategies/example_weights_13_pairs_ratio_zscore.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-13-pairs-ratio-zscore) |
| W14 | Pairs Trading (Hedge Ratio) | Market-neutral EWA/EWC on a rolling OLS hedge-ratio spread | [source](strategies/example_weights_14_pairs_hedge_ratio.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-14-pairs-hedge-ratio) |
| W15 | Cross-Sectional Momentum (L/S) | Long top-3 / short bottom-3 by 12-month return; monthly | [source](strategies/example_weights_15_cross_sectional_momentum.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-15-cross-sectional-momentum) |
| W16 | Cross-Sectional Reversal (L/S) | Long losers / short winners by 1-month return; weekly | [source](strategies/example_weights_16_cross_sectional_reversal.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-16-cross-sectional-reversal) |
| W17 | Vol-Targeted Trend | SMA trend basket scaled to a 10% volatility target | [source](strategies/example_weights_17_vol_target_trend.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-17-vol-target-trend) |
| W18 | Vol-Targeted Momentum | Momentum basket scaled to a 15% volatility target | [source](strategies/example_weights_18_vol_target_momentum.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-18-vol-target-momentum) |
| W19 | Risk Parity (Multi-Asset ERC) | Equal risk contribution across a multi-asset basket | [source](strategies/example_weights_19_risk_parity_multiasset.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-19-risk-parity-multiasset) |
| W20 | Risk Parity + Position Cap | Sector ERC chained with a 25% per-position cap | [source](strategies/example_weights_20_risk_parity_capped.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-20-risk-parity-capped) |
| W21 | Bollinger Band Reversion | Buy below the lower band, exit at the midline | [source](strategies/example_weights_21_bollinger_reversion.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-21-bollinger-reversion) |
| W22 | MACD Trend | Long while MACD is above its signal line | [source](strategies/example_weights_22_macd_trend.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-22-macd-trend) |
| W23 | FX Time-Series Momentum | Six-month trend across USD-quoted spot pairs; inverse-vol weights | [source](strategies/example_weights_23_fx_time_series_momentum.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-23-fx-time-series-momentum) |
| W24 | FX Cross-Sectional Momentum | Long strongest / short weakest XXX/USD pair; monthly | [source](strategies/example_weights_24_fx_cross_sectional_momentum.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-24-fx-cross-sectional-momentum) |
| W25 | Continuous Futures Trend Proxy | Diversified long/short trend on provider continuous series | [source](strategies/example_weights_25_continuous_futures_trend.py) | [view](https://backtester.quantjourney.cloud/strategies/example-weights-25-continuous-futures-trend) |
| W26 | Saved Sentiment Replay | Hold after a usable positive observation; shared availability and provenance | [source](strategies/example_weights_26_adanos_observations.py) | Local replay; see [guide](_docs/observations.md) |
| W27 | Cash Yield + Matched Benchmark | Trend rule with an assumed cash rate; compare with a market/cash mix at the same opening exposure | [source](strategies/example_weights_27_cash_yield_benchmark.py) | Sample or local replay; see [guide](docs/exposure-benchmark.md) |
| W28 | Randomized Entry Benchmark | Crossover entries against random entries with the same exits, sizing and costs | [source](strategies/example_weights_28_randomized_entries.py) | Sample or local replay; see [guide](docs/randomized-entries.md) |
| W29 | Paired Bootstrap Test | Mean daily return above the matched benchmark; block-bootstrap interval and p-value | [source](strategies/example_weights_29_paired_inference.py) | Sample or local replay; see [guide](docs/paired-inference.md) |
| W30 | Daily Return Attribution | Cash, fixed market allocation, timing, selection, sizing and costs; reference sensitivity | [source](strategies/example_weights_30_return_attribution.py) | Sample or local replay; see [guide](docs/alpha-decomposition.md) |
| W31 | Position Loss Duration | Sessions each executed position spent below its average entry cost | [source](strategies/example_weights_31_position_loss_duration.py) | Sample or local replay; see [guide](docs/position-loss-duration.md) |
| W32 | Strategy-Family Correction | 20 momentum variants against the equal-weight basket; single-test, Bonferroni and Romano-Wolf p-values | [source](strategies/example_weights_32_multiple_testing.py) | Sample or local replay; see [guide](docs/multiple-testing.md) |
| W33 | Permutation Test | Momentum variant against shifted weights and scrambled prices; the whole 20-variant search on each scrambled market | [source](strategies/example_weights_33_permutation_test.py) | Sample or local replay; see [guide](docs/permutation-test.md) |
| W34 | Monte Carlo Bootstrap | Block-bootstrap ranges for total return and maximum drawdown of one strategy path; three block lengths | [source](strategies/example_weights_34_monte_carlo_bootstrap.py) | Sample or local replay; see [guide](docs/monte-carlo-bootstrap.md) |
| W35 | Parameter Robustness | In-sample vs out-of-sample ranking of a momentum grid, fixed split and rolling folds | [source](strategies/example_weights_35_parameter_robustness.py) | Sample or local replay; see [guide](docs/parameter-robustness.md) |
| W36 | Round Trips + MAE/MFE | FIFO round trips of an order-mode trend rule with fill-timed excursions, against position episodes | [source](strategies/example_weights_36_round_trips.py) | Sample or local replay; see [guide](docs/round-trips.md) |
| W37 | Crisis-Period Analysis | Equal-weight basket and a 200-session trend filter in each bundled crisis window: return, drawdown, Sharpe, beta | [source](strategies/example_weights_37_crisis_periods.py) | Sample or local replay; see [guide](docs/crisis-analysis.md) |
| W38 | Factor Attribution | Momentum portfolio regressed on market, momentum and low-volatility factors built from the same stocks | [source](strategies/example_weights_38_factor_attribution.py) | Sample or local replay; see [guide](docs/factor-attribution.md) |
| W39 | Exposures + Turnover | Monthly long/short momentum book: long and short exposure, dollar turnover, volume participation | [source](strategies/example_weights_39_exposures_turnover.py) | Sample or local replay; see [guide](docs/exposures-turnover.md) |
| W40 | Liquidity | Amihud illiquidity per stock and for the long and short books; zero-return days and daily range | [source](strategies/example_weights_40_liquidity.py) | Sample or local replay; see [guide](docs/liquidity.md) |
| W41 | Stress Scenarios | Historical windows and one-day versus constant shocks on the holdings of a momentum book | [source](strategies/example_weights_41_stress_scenarios.py) | Sample or local replay; see [guide](docs/stress-scenarios.md) |
| W42 | Quality | How do debt and accruals change a profitability ranking? | [source](strategies/example_weights_42_cross_sectional_quality.py) | [Local replay](_docs/cross-sectional.md) |
| W43 | Value | Which stocks look inexpensive against earnings, cash flow and equity? | [source](strategies/example_weights_43_value.py) | [Local replay](_docs/cross-sectional.md) |
| W44 | Quality and Value | Does a separate value rank change the quality portfolio? | [source](strategies/example_weights_44_quality_value.py) | [Local replay](_docs/cross-sectional.md) |
| W45 | Fundamental Momentum | Which businesses improved against the previous year? | [source](strategies/example_weights_45_fundamental_momentum.py) | [Local replay](_docs/cross-sectional.md) |
| W46 | Quality and Price Momentum | Does price momentum change the quality selection? | [source](strategies/example_weights_46_quality_price_momentum.py) | [Local replay](_docs/cross-sectional.md) |
| W47 | Absolute screening | Which companies pass all three financial limits? | [source](strategies/example_weights_47_absolute_screen.py) | [Local replay](_docs/cross-sectional.md) |
| W48 | Fundamental improvement | Which companies grew sales, earnings and operating margin together? | [source](strategies/example_weights_48_fundamental_improvement.py) | [Local replay](_docs/cross-sectional.md) |
| W49 | Sequential screening | Which high-yield stocks generate the most cash per unit of assets? | [source](strategies/example_weights_49_sequential_screen.py) | [Local replay](_docs/cross-sectional.md) |
| W50 | Fundamental and technical confirmation | Does the price trend confirm profitability and earnings growth? | [source](strategies/example_weights_50_trend_confirmation.py) | [Local replay](_docs/cross-sectional.md) |

W23-W25 are price-return research proxies. They do not apply FX lots or futures
multipliers to PnL and do not model financing, margin, or controlled futures
rolls.

**Order-based (20)** — explicit orders through the fill engine (slippage, commissions, blotter):

| # | Strategy | Order type | Idea | Code | Results |
|:--|:--|:--|:--|:--|:--|
| O01 | Market SMA Crossover | Market | Buy SMA(20) crossing above SMA(50), sell on reverse | [source](strategies/example_orders_01_market_sma_cross.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-01-market-sma-cross) |
| O02 | Market RSI Reversion | Market | Buy RSI(14) < 35, sell RSI > 60 | [source](strategies/example_orders_02_market_rsi_reversion.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-02-market-rsi-reversion) |
| O03 | Limit RSI Dip Buyer | Limit | Passive buy-limit below the close on weak RSI | [source](strategies/example_orders_03_limit_rsi_dip.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-03-limit-rsi-dip) |
| O04 | Limit Trend Pullback | Limit | In an uptrend, wait for a 1% pullback to enter | [source](strategies/example_orders_04_limit_trend_pullback.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-04-limit-trend-pullback) |
| O05 | Stop Breakout Entry | Stop | Buy-stop above the recent 20-day high | [source](strategies/example_orders_05_stop_breakout_entry.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-05-stop-breakout-entry) |
| O06 | Protective Stop Loss | Market + Stop | Trend entry with a 5% protective stop | [source](strategies/example_orders_06_stop_loss_protection.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-06-stop-loss-protection) |
| O07 | Stop-Limit Breakout | Stop-Limit | Enter breakouts but cap the maximum fill price | [source](strategies/example_orders_07_stop_limit_breakout.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-07-stop-limit-breakout) |
| O08 | Stop-Limit Protection | Market + Stop-Limit | Trend entry, downside protected by a stop-limit sell | [source](strategies/example_orders_08_stop_limit_protection.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-08-stop-limit-protection) |
| O09 | Trailing Stop Trend | Trailing Stop | Trend entry, 4% trailing stop manages the exit | [source](strategies/example_orders_09_trailing_stop_trend.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-09-trailing-stop-trend) |
| O10 | RSI + Trailing Stop | Trailing Stop | Oversold RSI entry, 5% trailing stop for risk | [source](strategies/example_orders_10_trailing_stop_rsi.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-10-trailing-stop-rsi) |
| O11 | Trailing Stop-Limit | Trailing Stop-Limit | Trailing stop that converts to a limit on trigger | [source](strategies/example_orders_11_trailing_stop_limit.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-11-trailing-stop-limit) |
| O12 | Bracket Trend | Bracket | Trend entry with a +6% / -3% bracket | [source](strategies/example_orders_12_bracket_trend.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-12-bracket-trend) |
| O13 | Bracket RSI Reversion | Bracket | RSI dip with a +4% / -2% bracket | [source](strategies/example_orders_13_bracket_rsi_reversion.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-13-bracket-rsi-reversion) |
| O14 | OCO Dip or Breakout | OCO | Competing buy-limit (dip) and buy-stop (breakout) | [source](strategies/example_orders_14_oco_dip_or_breakout.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-14-oco-dip-or-breakout) |
| O15 | Intraday 5m Bracket Reversion | Bracket | Oversold-RSI dips with a tight +0.6% / -0.4% bracket; 5-min bars | [source](strategies/example_orders_15_intraday_5m_bracket_reversion.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-15-intraday-5m-bracket-reversion) |
| O16 | Intraday 30m Stop Breakout | Stop | Buy-stop above the 12-bar high, fixed holding period; 30-min bars | [source](strategies/example_orders_16_intraday_30m_stop_breakout.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-16-intraday-30m-stop-breakout) |
| O17 | Monthly Rotation (orders) | Market | Event-driven monthly momentum rotation, executed with orders | [source](strategies/example_orders_17_monthly_rotation_orders.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-17-monthly-rotation-orders) |
| O18 | Signal-Change Rotation (orders) | Market | Trade only on SMA trend-signal flips (no calendar) | [source](strategies/example_orders_18_signal_change_rotation_orders.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-18-signal-change-rotation-orders) |
| O19 | FX Momentum with Standard Lots | Market | Contract-aware whole-lot momentum on USD-quoted spot pairs | [source](strategies/example_orders_19_fx_momentum_lots.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-19-fx-momentum-lots) |
| O20 | Futures Donchian Contracts | Market | Whole-contract ATR sizing on provider continuous futures | [source](strategies/example_orders_20_futures_donchian_contracts.py) | [view](https://backtester.quantjourney.cloud/strategies/example-orders-20-futures-donchian-contracts) |

O19-O20 consume provider contract specifications. Multipliers and lot sizes are
applied. Cross-currency conversion, FX swaps, dated-futures selection, and
controlled roll execution remain out of scope; unsupported cross-currency FX
accounting is rejected rather than approximated.

**Walk-forward & optimization (5)** — prove a strategy generalizes:

| # | Example | Idea | Code | Results |
|:--|:--|:--|:--|:--|
| WF01 | Rolling Walk-Forward | Sliding fixed-length train/test windows with a pre-OOS purge | [source](strategies/example_wf_01_rolling_walkforward.py) | [view](https://backtester.quantjourney.cloud/strategies/example-wf-01-rolling-walkforward) |
| WF02 | Expanding Walk-Forward | Ever-growing training window vs sliding test window | [source](strategies/example_wf_02_expanding_walkforward.py) | [view](https://backtester.quantjourney.cloud/strategies/example-wf-02-expanding-walkforward) |
| WF03 | Anchored + Pre-OOS Purging | Fixed and percentage-based exclusions before each test window | [source](strategies/example_wf_03_anchored_purge_embargo.py) | [view](https://backtester.quantjourney.cloud/strategies/example-wf-03-anchored-purge-embargo) |
| WF04 | Grid Search | Exhaustive SMA fast/slow tuning scored by real backtests | [source](strategies/example_wf_04_grid_search_optimization.py) | [view](https://backtester.quantjourney.cloud/strategies/example-wf-04-grid-search-optimization) |
| WF05 | Optuna TPE + Walk-Forward | Bayesian parameter search, then out-of-sample validation | [source](strategies/example_wf_05_optuna_tpe_optimization.py) | [view](https://backtester.quantjourney.cloud/strategies/example-wf-05-optuna-tpe-optimization) |

WF01-WF03 default to `slice_diagnostics`: train/test metrics are computed from
one full-period NAV so examples run quickly and remain easy to inspect. To run
a fuller per-fold strategy re-run/refit, enable:

```bash
QJ_WF_MODE=per_fold_refit ./strategy.sh example_wf_01_rolling_walkforward
```

The logs and walk-forward summary report the active mode. Per-fold refit is
slower because each fold runs the strategy again through the data/preparation
pipeline. Factories receive ISO date strings, and the runner fails closed if
the returned NAV escapes the requested fold bounds. Learned preprocessing must
still be fitted on training data only.

`extra_pre_oos_purge_pct` extends the exclusion immediately before OOS; the
legacy `embargo_pct` alias does not implement classical post-test embargo.

### Verify a local experiment (0.18.0)

Use a complete matrix of daily net returns. Each column represents one tested configuration.
The first column in the CSV must contain unique trading dates in increasing order.

```python
import pandas as pd
from backtester.walkforward.folds.cpcv import CPCVFoldScheme

returns = pd.read_csv("validation/selection_returns.csv", index_col=0, parse_dates=True)
scheme = CPCVFoldScheme(groups=6, test_groups=2, purge=5, embargo=5)
paths = scheme.select(returns, annual_rate=0.0)
print((1 + paths).prod() - 1)
```

The evaluator ranks candidates on each training set. It uses the selected returns on the test dates.
The 15 splits produce five dependent diagnostic paths. They can include training dates after a test date.
For a fresh fit, call `scheme.evaluate(dates, fit_predict, label_end=label_end)`.
The callback must fit only on the supplied training dates and return a series indexed by the exact test dates.
Keep chronological walk-forward results separate.

Use `backtester.research.experiments.record_experiment` to append outcomes to a local POSIX journal.
Use `backtester.research.audit.verify(path, checkpoint=trusted_tip)` to check the chain.
Keep the trusted tip separately. Recompute file hashes to check artifacts.
Keep the original configuration, return matrix and failure details in separate files.
The journal records the trial outcomes that you supply. It cannot detect an omitted trial.
A checkpoint identifies the last entry of a specific journal snapshot.
Store that snapshot and its checkpoint under separate access controls.
Verify the snapshot before you compare it with a later run.

### Interpret optimization results

Optimizer runs report DSR with raw/effective trial counts plus a rolling top-K
rank-failure diagnostic. The latter is not canonical CSCV PBO.

WF04-WF05 are optimization workflows and should be read as selection
diagnostics rather than a simple winner-takes-all backtest.

Long/short examples (W13–W16) are market-neutral; short borrow/financing is not
modeled (a documented research approximation).

## Data Granularity

`Backtester(..., granularity="1d")` remains the default. For yfinance-backed
`/bt/prepare` data you can request historical intraday bars with values such as
`1m`, `5m`, `15m`, `30m`, or `1h`; numeric aliases like `granularity=5` are
normalized to `5m`.

```python
strategy = MyStrategy(
    api_key="...",
    instruments=["AAPL", "MSFT"],
    backtest_period={"start": "2026-06-01", "end": "2026-06-05"},
    source="yfinance",
    granularity="5m",
)
```

Intraday availability depends on yfinance history coverage for the requested
symbols and dates.

## Strategy Skeleton

```python
import asyncio
import os
import pandas as pd

from backtester import Backtester


class MyStrategy(Backtester):
    def _compute_signals(self) -> pd.DataFrame:
        close = self.instruments_data.get_feature("adj_close")
        fast = close.rolling(20).mean()
        slow = close.rolling(60).mean()
        return ((fast > slow) & fast.notna() & slow.notna()).astype(float)

    def _compute_weights(self) -> pd.DataFrame:
        signals = self.instruments_data.get_feature(
            "strategies", self.strategy_name, "signals"
        )
        active = signals.sum(axis=1).replace(0, pd.NA)
        return signals.div(active, axis=0).fillna(0.0)

    def _compute_positions(self) -> None:
        pass


async def main() -> None:
    strategy = MyStrategy(
        api_key=os.environ["QJ_API_KEY"],
        strategy_name="sma_research",
        instruments=["AAPL", "MSFT", "NVDA"],
        backtest_period={"start": "2024-01-01", "end": "2025-01-01"},
        source="yfinance",
        granularity="1d",
        initial_capital=100_000,
    )
    await strategy.run_strategy()
    strategy.print_summary()


if __name__ == "__main__":
    asyncio.run(main())
```

## Reports

By default a strategy run writes outputs under `reports/<strategy_name>/` or
the directory passed to `--output`:

- `summary.txt`
- `summary.json`
- `metrics.csv`
- `equity_curve.csv`
- `equity_curve.png`
- `dashboard.html`
- selected PNG charts under `plots/`
- `run_metadata.json`

Use `--no-reports` when you only want calculation and run metadata:

```bash
./strategy.sh example_weights_01_sma_daily --no-reports --output /tmp/qj-reports
```

## Assumptions & Limitations

- Example strategies are research templates, not production trading systems.
- Long/short examples do not model borrow fees, stock-loan availability,
  financing, or margin interest by default.
- Commissions, slippage, volume participation, and market impact are model
  assumptions. Treat them as part of the research contract.
- The deterministic sample dataset is illustrative. It is not historical market
  data and should not be used to judge strategy quality.
- Historical intraday availability depends on the upstream provider and the
  requested symbols, dates, and granularity.
- Walk-forward and optimization diagnostics help expose overfit risk, but a
  good in-sample or single out-of-sample result is not proof of robustness.
  Check whether a run used `slice_diagnostics` or `per_fold_refit`.

The runtime package is imported as `backtester`.

## License

Apache License 2.0.
