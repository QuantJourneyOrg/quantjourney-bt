Tags: backtester, market-impact
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Estimate the cost and feasibility of a trade

Average daily volume (ADV) measures typical quantity traded per session.
Participation measures the share of that volume required by an order.
Use share quantities with share volume. Use trade value with dollar volume for the [liquidity report](liquidity.md).

## Trace the equity replay

The research model uses the previous 20 volumes and the sample deviation of 20 prior close returns.
It shifts the observations before it calculates either input. It needs 21 prior closes for a complete volatility window.
The model rejects an invalid volatility estimate or a missing or nonpositive volume estimate at execution.

For quantity Q and reference price P, the [impact model](../backtester/execution/slippage.py) computes

- Participation = |Q| / max(ADV, 1).
- Price change = |P| × 0.1 × daily volatility × square root of participation.

The research model adds a separate spread adjustment. A buy pays more and a sale receives less.
This is a scenario estimate. It cannot establish that the market could execute the order.

## Check the first usable estimate

Run from the repository root with the development dependencies installed. The inputs are illustrative.

```python
import pandas as pd
from backtester.research.capacity import history

bars = pd.read_csv("tests/fixtures/observations/prices_two_years.csv", parse_dates=["date"])
data = bars.loc[bars.symbol == "AAPL"].set_index("date")
adv, sigma = history({k: data[[k]] for k in ("close", "volume")})
assert adv.iloc[20, 0] == data.volume.iloc[:20].mean()
assert pd.isna(sigma.iloc[20, 0]) and pd.notna(sigma.iloc[21, 0])
```

With a participation cap and `Impact`, `EquityFills` rounds the allowed quantity down.
Other slippage models use the generic fill engine capacity rule.
It multiplies ADV by the participation limit and the expected opening volume fraction.
A missing ADV gives zero capacity in this check. The generic fill engine can use a shorter available history.

## Compare account sizes

Report the peak planned participation by symbol and date. Also report fills and unfilled quantities.
For a fixed trade schedule, a first estimate is current capital × participation limit / peak participation.
This assumes proportional trades. Rerun at the proposed size because rounding, costs and partial fills can change the schedule.
A small change in annual return alone does not establish capacity.

[Implementation](../backtester/research/capacity.py) · [Related checks](../tests/test_liquidity.py)

## Changes in 0.21.1

An opening participation limit uses prior average volume times participation times `expected_open_volume_fraction`.
The last factor defaults to one.
A cost multiplier applies to spread, impact and commission.

## Cumulative volume in 0.22.0

The execution engine tracks total filled quantity for each instrument on each bar.
A later fill pays the change in total modeled impact for its additional quantity at its own reference price.
Splitting an order at one price cannot reduce the total square-root impact.

## Changelog

- 2027-01-02 — Document cumulative volume in the local candidate — ADR-431.

- 2027-01-02 — Document the calculation and its limits — ADR-431.

- 2026-12-30 — Document market impact in source version 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
