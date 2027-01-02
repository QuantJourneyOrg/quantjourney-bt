Tags: backtester, rebalancing
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Separate a rebalance decision from its fill

A target is a desired fraction of account value. A holding can drift away from its target as prices change.
An absolute drift threshold of 0.05 means five percentage points. A relative threshold scales the difference by the target.

## Choose a trigger

- Use the monthly preset for a business month-end schedule. Supply exact calendar dates for an audited schedule.
- Explicit dates replace the generated calendar. Other enabled triggers can still request a trade between dates.
- A signal-change trigger compares target weights after normalization. A raw signal change need not change a target.
- Supply benchmark returns for a tracking error check. Verify support for the chosen mode before relying on a trigger.

## Inspect the monthly preset

Run from the repository root with the development dependencies installed. The inputs are illustrative.

```python
from backtester.portfolio.rebalance import RebalancePresets

policy = RebalancePresets.MONTHLY_WITH_DRIFT
assert policy.frequency == "BME"
assert policy.drift_type == "absolute" and policy.drift_threshold == 0.05
```

A monthly review can occur without a drift breach.
Compare a calendar-only run with the combined policy. Record reasons, actual fills, turnover and cash.

## Choose the execution convention

Fast weight accounting uses close-to-close returns. In order mode, OPEN and CLOSE select the next bar event.
VWAP_WINDOW is reserved. The order mode rejects this setting.
The conservative funding policy can reject purchases when cash is insufficient.
Staged funding for long-only targets waits for proceeds. A retry can trade at a different price.
Inspect the remaining quantity and tracking difference at the retry limit. See [order execution](order-execution.md).

[Implementation](../backtester/portfolio/rebalance.py) · [Related checks](../tests/test_weight_order_execution.py)

## Changes in 0.21.1

The engine cannot increase a target to replace a missing quote.
It charges frozen positions against gross and margin limits first.
Check the counts for target, actual and untradeable limit violations.

## Weight scaling in 0.22.0

Set `cash_buffer` in the constructor. The default is 0.05. A dated series uses only the last available setting.
The engine multiplies each weight target by `gross_scaler`, which equals one minus the buffer.
This scales the target. It cannot guarantee a final cash balance after price changes, costs or partial fills.
Direct orders supply their own quantities.

For a short or leveraged fast target, set `allow_leverage=True` explicitly.
The engine warns that the fast account has no interest or stock loan costs.
Use a [financed order account](financing.md) to measure these costs.

## Policy checks in 0.23.0

Use a positive calendar interval or set `frequency=None` for a policy that uses only triggers.
Set `max_drawdown_trigger` to a value from minus one up to, but excluding, zero.
Set a finite, non-negative `drift_threshold` for partial rebalancing.
The policy rejects an invalid weekday, a negative threshold or an unknown action at construction.

The O17 example submits purchases in order of decreasing momentum.
The order matters when earlier orders reserve some of the available margin.
Keep the same instrument order when equal scores occur.

## Changelog

- 2027-01-02 — Document policy checks in the local candidate — ADR-431.

- 2027-01-02 — Document weight scaling in the local candidate — ADR-431.

- 2027-01-02 — Document the calculation and its limits — ADR-431.

- 2026-12-30 — Document rebalancing in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
