Tags: backtester, corporate-actions
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Account for equity events on raw prices

Since 0.19.0, the daily order simulator can process splits, dividend claims and final settlements.
Use this mode when you need the position and cash history behind a return.
If prices already include these events, applying them again can count the same economic change twice.

## Configure the account

Pass `equity_events=EquityEvents("raw", actions, membership)` to `ExecutionSimulator`.
Use unit equity contracts, `fill_at="open"`, zero separate cash yield and the same ordered symbols in the ledger and price columns.
Pass aligned raw open, high, low, close and volume tables to `run`.
Supply unique, increasing session labels at midnight UTC. The engine trusts your price basis declaration.
The `Backtester` constructor also accepts these events in both order modes.
Use `execution_mode="orders"` or `execution_mode="weights", weight_execution="orders"`.
Set `price_basis="raw"` and `fill_at="open"`. Fast weight calculations reject explicit events.

Create each event with `Action(symbol, session, known_at, kind, value, pay_session=None)`.
The session must exist in the price index. The timezone-aware announcement must precede that session strictly.
Use at most one action of each kind per symbol per session.
On the same date the engine applies the split first, the dividend second and the delisting last.
A dividend on the split date uses the new share count. The engine rejects events after a delisting.
Supply a finite `Decimal` value using these units.

| Kind | Value | Before the opening fills |
|---|---|---|
| `split` | Positive new shares per old share | Multiply signed units and lagged share volumes by the ratio. Divide entry and prior reference prices by it. |
| `dividend` | Positive cash per share | Record the prior signed position times the dividend. Pay the claim on `pay_session`. |
| `delist` | Nonnegative terminal cash per share | Cancel orders, add signed units times proceeds to cash, clear the position and block future fills. |

A 2-for-1 split turns two shares at 10 into four at 5. A reverse split with ratio 0.5 reverses that conversion.
Fractional units remain. No cash replaces them. Splits cancel pending strategy orders.
From 0.20.0, the simulator rescales pending [maintenance exits](margin-liquidation.md) during a split.

Only dividends take a payment date. Use midnight UTC on or after the ex-date.
A payment inside the sample must coincide with a session. A later payment remains outstanding at the end.
The ex-date determines entitlement before fills. Selling at that open preserves the claim. Buying at that open creates no claim.
A short position produces a negative claim. Payment moves the signed amount into cash.

## Reconcile a dividend

Run this example from the source checkout with development dependencies.
It reuses the [five-session test account](../tests/unit/test_corporate_actions.py), which starts with USD 100.
Its order map uses zero-based decision rows. Fills occur at the following open.

```python
from decimal import Decimal
from backtester.portfolio.corporate_actions import Action, EquityEvents
from tests.unit.test_corporate_actions import dates, replay

event = Action("AAPL", dates[2], dates[1], "dividend", Decimal("1"), dates[4])
for qty in (2, -2):
    sim, result = replay(EquityEvents("raw", (event,)), {0: qty, 1: -qty}, [10, 10, 9, 9, 9])
    assert result.receivables.tolist() == [0, 0, qty, qty, 0]
    assert result.cash.iloc[2] == 100 - qty
    assert result.nav.tolist() == [100] * 5
    print(sim.action_book.history)
```

The long account has 98 cash plus a claim of 2 after the sale. The short account has 102 cash and owes 2.
Both finish with 100 cash. Net asset value (NAV) equals cash plus signed position values plus net claims.
Positive net claims do not increase buying power. Payments can combine several claims into one net cash movement.
The ledger uses floating point at its accounting boundary.

## Reconcile a delisting

Use the same imports and test account.

```python
actions = (
    Action("AAPL", dates[2], dates[1], "split", Decimal("2")),
    Action("AAPL", dates[3], dates[2], "delist", Decimal("4")),
)
sim, result = replay(EquityEvents("raw", actions), {0: 2, 1: 2, 3: 1}, [10, 10, 5, 4, 4])
assert result.positions.AAPL.tolist() == [0, 2, 4, 0, 0]
assert result.nav.iloc[-1] == 96
```

The split cancels the second purchase. Four shares settle for 16. The account holds 80 + 16 = 96.
Settlement changes the ledger directly. Reconcile the event history as well as the trade blotter.
A held equity without a valid closing mark or a settlement stops the run.
The simulator cannot infer missing events. Check [missing marks](data-validation.md) separately. [Membership removal](cross-sectional.md#membership-at-execution) alone pays nothing.

[Event rules](../backtester/portfolio/corporate_actions.py) · [Fill engine](../backtester/execution/fill_engine.py) · [Ledger](../backtester/portfolio/accounting/ledger.py) · [Simulator](../backtester/execution/simulator.py)

## Launcher settings in 0.22.0

Supply the same dated actions for each execution that you compare.
The `Backtester` constructor can pass an `EquityEvents` object to the simulator.

```python
from backtester.portfolio.corporate_actions import EquityEvents

settings = dict(
    execution_mode="orders",
    price_basis="raw",
    equity_events=EquityEvents("raw", actions, membership),
    fill_at="open",
    cash_buffer=0.05,
)
```

Use your verified `actions` and `membership` in this example. Pass `**settings` to your strategy constructor.
A direct order specifies its own quantity. The cash buffer scales weight targets.
Inspect `portfolio_data.receivables` before you compare cash and account value.
See the [account reconciliation](portfolio-accounting.md) and [launcher tests](../tests/unit/test_engine_audit.py).

## Changelog

- 2027-01-02 — Document launcher settings in the local candidate — ADR-431.

- 2026-12-30 — Document raw equity events in 0.19.0 and split treatment in 0.20.0 — 6709812, f80bf97.

## Roadmap

No further delivery date is set.
