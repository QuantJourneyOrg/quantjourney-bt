Tags: backtester, financing
Created: 2026-12-30
Updated: 2027-01-02
ADRs: ADR-431
Repos: quantjourney-bt

# Calculate interest and stock borrow charges

From 0.20.0, `ExecutionSimulator` accepts `financing=Financing(debit_rate, borrow_rates, maintenance)`.
Enable [raw equity accounting](corporate-actions.md) even when the action tuple is empty.
Use separate parameters for [maintenance liquidation](margin-liquidation.md) and pre-trade limits.
The default simulator does not infer a rate from the Sharpe calculation.

## Supply annual rates

- `debit_rate` applies to negative account cash.
- `borrow_rates` maps each short symbol to its annual fee. Supply an explicit zero for a zero fee.
- `maintenance` is the minimum equity fraction of gross exposure. It must exceed zero and cannot exceed one.

Use finite, nonnegative `Decimal` fractions. A missing rate for a short position at the close stops the run.
Use constant terms for this model. It has no dated rate curve, borrow availability, recalls or broker tiers.
It pays no interest on positive cash. A separate cash yield is incompatible with raw equity events.

## Follow one accrual

At the close, the simulator saves two annual charges from settled cash C and signed market values V.
For d calendar days until the next session, the charges are

- Debit interest = max(−C, 0) × debit_rate × d / 365.
- Borrow fee = sum of max(−Vᵢ, 0) × borrow_ratesᵢ × d / 365 over short positions.

The denominator stays 365 in leap years. Before the next open, both charges reduce cash.
The prior close sets the amount even if the opening price changes. Events and fills follow accrual.
No charge precedes the first observation. The simulation makes no accrual beyond the last date.

## Connect a daily order account

Run this example from the repository root. It uses six rows from the synthetic [price file](../tests/fixtures/observations/prices_two_years.csv).
The example assumes no corporate actions and uses the rates from the weekend test below.
For a real account, supply the event history and the applicable rates.

```python
from decimal import Decimal as D
import pandas as pd
from backtester.execution.contract_spec import get_contract_spec
from backtester.execution.fill_engine import FillEngine
from backtester.execution.order_types import Order, OrderSide
from backtester.execution.simulator import ExecutionSimulator
from backtester.portfolio.accounting.ledger import PortfolioLedger
from backtester.portfolio.corporate_actions import EquityEvents
from backtester.portfolio.financing import Financing

bars = pd.read_csv("tests/fixtures/observations/prices_two_years.csv")
bars["date"] = pd.to_datetime(bars["date"], utc=True)
bars = bars.loc[bars.symbol == "AAPL"].set_index("date").sort_index().head(6)
frames = {k: bars[[k]].rename(columns={k: "AAPL"})
          for k in ("open", "high", "low", "close", "volume")}
ledger = PortfolioLedger(initial_cash=100, instruments=["AAPL"],
                         contract_spec_resolver=get_contract_spec)
engine = FillEngine()
sim = ExecutionSimulator(
    fill_engine=engine, ledger=ledger, equity_events=EquityEvents("raw"),
    financing=Financing(D("0.365"), {"AAPL": D("0.365")}, D("0.25")),
)

def decide(day, *args):
    if day == bars.index[0]:
        engine.submit(Order(instrument="AAPL", quantity=1, side=OrderSide.SELL))

result = sim.run(open_=frames.pop("open"), on_bar=decide, **frames)
assert result.positions.AAPL.iloc[:2].tolist() == [0, -1]
assert any(row.get("borrow", 0) > 0 for row in sim.funding_book.history)
```

The order opens a short position on the second date. The first borrow fee applies after that close.
Inspect `sim.funding_book.history` for charges and `result.cash` for settled cash.

## Check the Friday to Monday interval

Run from the source checkout with development dependencies.
The [weekend test](../tests/unit/test_financing.py) uses a deliberately high rate to make the arithmetic visible.
These are test assumptions, not broker quotes.

```python
from decimal import Decimal as D
from backtester.portfolio.corporate_actions import EquityEvents
from backtester.portfolio.financing import Financing
from tests.unit.test_corporate_actions import replay

terms = Financing(D("0.365"), {"AAPL": D("0.365")}, D("0.25"))
for qty, charge in [(12, "interest"), (-2, "borrow")]:
    sim, result = replay(EquityEvents("raw"), {0: qty}, [10] * 5, terms)
    monday = next(row for row in sim.funding_book.history if row.get("days") == 3)
    assert monday[charge] == D("0.06")
    assert round(result.nav.iloc[2], 2) == 99.94
```

The long account spends 120 from 100 cash. The short account borrows two shares worth 20.
Each incurs 20 × 0.365 × 3 / 365 = 0.06 in its own cost category.
A portfolio can incur both charges. Borrow fees use short exposure even when total cash is positive.

Inspect `sim.funding_book.history` for amounts and `result.funding_profile` for model labels.
Retain the explicit rates and maintenance fraction with the run. The labels alone cannot reproduce the configuration.
Do not deduct the recorded charges again from NAV returns.

[Financing code](../backtester/portfolio/financing.py) · [Session order](../backtester/execution/simulator.py) · [Tests](../tests/unit/test_financing.py)

## Opening exposure checks in 0.22.0

The engine checks maintenance after the opening events and before execution.
The check uses current opening quotes and the last known marks for missing quotes.
A breach stops new strategy orders. A new liquidation cannot use the price that triggered it at the open.
An active liquidation continues across sessions. A recovery in the closing price does not cancel the halt.
A split changes only the quantity still to execute. The historical fills keep their original units.
After a reverse split, the contract step can leave a residual. Check `unliquidated` for this balance.

## Financing through the launcher in 0.22.0

Pass `financing=terms` and `price_basis="raw"` to the strategy constructor.
Use direct orders or weight orders at the next open. An omitted event list means that the engine has no corporate actions.
Supply the actual [corporate actions](corporate-actions.md) when they apply.
The fast weight path rejects explicit financing. It has no borrow ledger.

Check `financing_model` and `borrow_model` in the run metadata.
The `funding_profile` shows whether a maintenance breach stopped trading.
Check any remaining positions in `unliquidated`. A missing price can delay liquidation.

## Changelog

- 2027-01-02 — Document financing through the launcher in the local candidate — ADR-431.

- 2027-01-02 — Document opening exposure checks in the local candidate — ADR-431.

- 2026-12-30 — Document ACT/365 charges in 0.20.0 — f80bf97.

## Roadmap

No further delivery date is set.
