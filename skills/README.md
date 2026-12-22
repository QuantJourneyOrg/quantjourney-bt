# Skills

Guidance packs for AI-assisted research with the QuantJourney Backtester. Each
skill is a short `SKILL.md` that teaches an AI coding assistant the engine's
conventions — the real API, timing rules, and what "good" looks like — so it
follows the framework instead of guessing.

## How to use

When you work with an AI assistant, point it at the relevant `SKILL.md` (open
the file, or reference its path) before asking it to write, review, or interpret.
The skill gives it the conventions used by the examples in `strategies/`.

[Evaluate a coding agent with 30 research tasks](#research-tasks-for-coding-agents).

## Available skills

| Skill | Use it to |
|:--|:--|
| [`qj-strategy-ideas`](qj-strategy-ideas/SKILL.md) | Turn an idea into a runnable strategy — weights vs orders, the nearest example, the two-method pattern. |
| [`qj-strategy-author`](qj-strategy-author/SKILL.md) | Write a clean, focused example strategy. |
| [`qj-strategy-reviewer`](qj-strategy-reviewer/SKILL.md) | Review a strategy for look-ahead, exposure, cost realism, and mode fit. |
| [`qj-report-analyst`](qj-report-analyst/SKILL.md) | Read a report and its plots and judge whether the result is trustworthy. |
| [`qj-config-helper`](qj-config-helper/SKILL.md) | Configure the engine — parameters, rebalance policy, risk overlays, granularity. |

## Typical flow

1. **Idea** → `qj-strategy-ideas` to draft a runnable strategy.
2. **Write** → `qj-strategy-author` to keep it clean and conventional.
3. **Configure** → `qj-config-helper` for the rebalance policy, risk overlay, and settings.
4. **Review** → `qj-strategy-reviewer` before trusting it.
5. **Interpret** → `qj-report-analyst` to read the report and judge the result.

See the repository [README](../README.md) and the
[strategy catalog](../strategies/README.md) for the examples these skills refer to.

## Research tasks for coding agents

Use a fresh checkout for each task. Use the same release, data, time limit and permissions across tools.
Read the relevant [skill](#available-skills) and the [public documentation](https://backtester.quantjourney.cloud/llms.txt).
Run sample data locally. Keep credentials and licensed data outside the workspace.

### Example request

Build a monthly momentum strategy using QuantJourney Backtester, include transaction costs, walk-forward validation and generate an HTML report.

Read skills/qj-strategy-author/SKILL.md and skills/qj-strategy-reviewer/SKILL.md. Find W04, W02 and WF01 in strategies/. Start from W04. Rank by trailing 12-month return at month-end and hold up to two positive names. Shift decisions once through the engine. Document the commission and slippage assumptions. Use bundled sample data only.

Run the strategy. Refit each rolling fold with a pre-test purge. Keep all selection inside training dates. Save the Python source, fold dates, test metrics and HTML report. Verify the files and show the rerun command. State any missing evidence. Do not invent results.

### Scoring

Run each task once. Save the model, version, elapsed time, commands, source, output and intervention count.
Give one point only if the run finishes without human correction and produces the requested evidence.
Check the evidence independently. Record failed and blocked attempts separately. Divide the points by 30.
These tasks have no published scores.

| Task | Starting example | Request | Evidence required |
| --- | --- | --- | --- |
| 1 | [W01](https://backtester.quantjourney.cloud/strategies/W01.md) | Rebuild the sector trend filter. | Show both moving averages, a one-bar delay and a capped weight row. |
| 2 | [W02](https://backtester.quantjourney.cloud/strategies/W02.md) | Measure the effect of a drift threshold. | Compare turnover at zero and five percentage points on identical dates. |
| 3 | [W04](https://backtester.quantjourney.cloud/strategies/W04.md) | Change quarterly dual momentum to monthly. | List ranking dates and the first holding change for both frequencies. |
| 4 | [W05](https://backtester.quantjourney.cloud/strategies/W05.md) | Compare inverse volatility with equal weights. | Reconcile one rebalance from trailing volatility and report both drawdowns. |
| 5 | [W10](https://backtester.quantjourney.cloud/strategies/W10.md) | Inspect a circuit breaker. | Show its trigger and first permitted re-entry or document that it never fired. |
| 6 | [W11](https://backtester.quantjourney.cloud/strategies/W11.md) | Quantify the effect of the cost gate. | Show which proposed rebalances it rejected and reconcile executed turnover. |
| 7 | [W12](https://backtester.quantjourney.cloud/strategies/W12.md) | Rebalance only positions outside their bands. | Show target, previous and realized weights on the same date. |
| 8 | [W13](https://backtester.quantjourney.cloud/strategies/W13.md) | Rebuild the spread from the two price series. | Check both legs and gross exposure on an entry date. |
| 9 | [W14](https://backtester.quantjourney.cloud/strategies/W14.md) | Estimate a rolling hedge ratio. | Identify the last observation used before each trading decision. |
| 10 | [W15](https://backtester.quantjourney.cloud/strategies/W15.md) | Check long and short exposure. | Show ranked constituents, net exposure and gross exposure on one rebalance. |
| 11 | [W17](https://backtester.quantjourney.cloud/strategies/W17.md) | Test two volatility targets. | Compare realized volatility and report the first date with sufficient history. |
| 12 | [W19](https://backtester.quantjourney.cloud/strategies/W19.md) | Reconcile risk contributions. | Show the covariance window, portfolio volatility and contribution sum. |
| 13 | [W20](https://backtester.quantjourney.cloud/strategies/W20.md) | Apply the individual weight limit. | Check the maximum allocation and reconcile residual cash. |
| 14 | [W27](https://backtester.quantjourney.cloud/strategies/W27.md) | Separate cash yield from market returns. | Compare the strategy and benchmark under identical cash assumptions. |
| 15 | [W28](https://backtester.quantjourney.cloud/strategies/W28.md) | Compare entry timing with randomized entries. | Save the random seed, matched holding rules and reference distribution. |
| 16 | [W29](https://backtester.quantjourney.cloud/strategies/W29.md) | Estimate uncertainty for paired excess returns. | Report the common dates, block size and confidence interval. |
| 17 | [W30](https://backtester.quantjourney.cloud/strategies/W30.md) | Reconcile a daily return. | Sum the reported components and quantify any residual. |
| 18 | [W32](https://backtester.quantjourney.cloud/strategies/W32.md) | Correct for selecting among momentum variants. | State the trial count and compare adjusted and unadjusted evidence. |
| 19 | [W34](https://backtester.quantjourney.cloud/strategies/W34.md) | Estimate drawdown uncertainty with block sampling. | Report seed, block length, resample count and drawdown quantiles. |
| 20 | [W37](https://backtester.quantjourney.cloud/strategies/W37.md) | Compare crisis windows. | Show actual coverage and exclude events outside the data range. |
| 21 | [W39](https://backtester.quantjourney.cloud/strategies/W39.md) | Audit turnover after a rebalance. | Reconstruct gross and net exposure from the holdings. |
| 22 | [O01](https://backtester.quantjourney.cloud/strategies/O01.md) | Trace one market order. | Report signal, submission, fill date, quantity and commission. |
| 23 | [O03](https://backtester.quantjourney.cloud/strategies/O03.md) | Compare a limit order with a market order. | Hold the signal fixed and count unfilled orders in each run. |
| 24 | [O12](https://backtester.quantjourney.cloud/strategies/O12.md) | Trace a bracket exit. | Reconcile entry size, stop, target, exit price and fees. |
| 25 | [O14](https://backtester.quantjourney.cloud/strategies/O14.md) | Audit competing orders. | Check that a fill cancels its sibling and record any exceptions. |
| 26 | [WF01](https://backtester.quantjourney.cloud/strategies/WF01.md) | Refit a rolling walk-forward study. | Show train and test ranges and fresh fits for every fold. |
| 27 | [WF02](https://backtester.quantjourney.cloud/strategies/WF02.md) | Compare expanding and rolling training windows. | Match test dates and show the two training histories. |
| 28 | [WF03](https://backtester.quantjourney.cloud/strategies/WF03.md) | Audit the gap before each test window. | Print the last training date, first test date and purge length. |
| 29 | [WF04](https://backtester.quantjourney.cloud/strategies/WF04.md) | Choose moving averages on training data. | Save the grid, selection criterion and untouched evaluation period. |
| 30 | [WF05](https://backtester.quantjourney.cloud/strategies/WF05.md) | Compare parameter search with a fixed rule. | Save trial settings and report results on disjoint test dates. |
