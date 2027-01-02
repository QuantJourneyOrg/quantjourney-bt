# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
"""Replay funded quarterly equity targets with lagged liquidity and volatility."""

import math
from dataclasses import replace
from decimal import Decimal
from typing import Any

import numpy as np

from backtester.execution.commission import FixedBpsCommission
from backtester.execution.contract_spec import ContractSpec
from backtester.execution.fill_engine import FillEngine
from backtester.execution.simulator import ExecutionSimulator, TargetWeightOrderExecutor
from backtester.execution.slippage import FixedBpsSlippage, MarketImpactSlippage
from backtester.portfolio.accounting.ledger import PortfolioLedger
from backtester.portfolio.rebalance import ExecutionRebalanceEngine
from backtester.risk.pre_trade import PreTradeRisk


def history(bars: Any) -> tuple[Any, Any]:
    prior = bars["close"].shift(1)
    return (
        bars["volume"].shift(1).rolling(20).mean(),
        prior.pct_change(fill_method=None).rolling(20).std(),
    )


class Impact:
    """The fill engine supplies the symbol before each synchronous bar."""

    def __init__(
        self, bars: Any, bps: int, volume: float = 1.0, vol: float = 1.0, *, multiplier: int = 1
    ):
        if not all(math.isfinite(x) and x >= 0 for x in (bps, vol, volume)) or volume == 0:
            raise ValueError("Invalid spread, volatility or volume multiplier")
        adv, sigma = history(bars)
        if type(multiplier) is not int or multiplier < 1:
            raise ValueError("Invalid impact cost multiplier")
        self.multiplier = multiplier
        self.adv = adv * volume
        self.sigma = sigma * vol
        self.bps = bps
        self.instrument = ""

    aggregate_impact = True

    def inputs(self, day: Any, instrument: str) -> tuple[float, float]:
        a, s = self.adv.at[day, instrument], self.sigma.at[day, instrument]
        if not (math.isfinite(a) and a > 0 and math.isfinite(s) and s >= 0):
            raise ValueError(f"No prior volume or volatility for {instrument} on {day}")
        return a, s

    def compute(self, price: float, quantity: float, side: Any, bar: Any) -> float:
        adv, sigma = self.inputs(bar.timestamp, self.instrument)
        shocked = MarketImpactSlippage(sigma_daily=sigma, adv=adv, eta=0.1).compute(
            price, quantity, side, bar
        )
        spread = FixedBpsSlippage(bps=self.bps).compute(price, quantity, side, bar) - price
        return price + self.multiplier * ((shocked - price) + spread)


class EquityFills(FillEngine):
    def _bar_fill_capacity(self, instrument: str, bar: Any) -> float | None:
        if self.max_volume_participation is None or not isinstance(self.slippage, Impact):
            return super()._bar_fill_capacity(instrument, bar)
        adv = self.slippage.adv.at[bar.timestamp, instrument]
        if not math.isfinite(adv) or adv <= 0:
            return 0.0
        return float(
            math.floor(adv * self.max_volume_participation * self.expected_open_volume_fraction)
        )

    def _match(self, instrument: str, bar: Any, *args: Any, **kwargs: Any) -> list[Any]:
        model = self.slippage
        if not isinstance(model, Impact):
            return super()._match(instrument, bar, *args, **kwargs)
        prior = model.instrument
        model.instrument = instrument
        try:
            return super()._match(instrument, bar, *args, **kwargs)
        finally:
            model.instrument = prior


def simulate(
    bars: Any,
    targets: Any,
    policy: Any,
    study: Any,
    capital: Decimal,
    impact: Impact | None = None,
    multiplier: int = 1,
    participation: float | None = None,
    funding_policy: str = "conservative",
    deferred: list[dict[str, Any]] | None = None,
    records: list[Any] | None = None,
    expected_open_volume_fraction: float = 1.0,
    continuous_account: bool = False,
) -> tuple[Any, list[Any], int]:
    """Submit long-only targets at quarter end. Use the existing next-open ledger."""
    if not capital.is_finite() or capital <= 0 or multiplier < 1:
        raise ValueError("Expected positive capital and cost multiplier")
    if (
        targets.empty
        or not targets.index.is_unique
        or not targets.columns.is_unique
        or not targets.index.is_monotonic_increasing
        or not np.isfinite(targets).all().all()
        or (targets < 0).any().any()
        or (targets.sum(axis=1) > 1.00000001).any()
    ):
        raise ValueError("Expected ordered long-only targets")
    dates, symbols = targets.index, list(targets.columns)
    change = (
        np.flatnonzero(
            (dates.year[1:] != dates.year[:-1]) | (dates.quarter[1:] != dates.quarter[:-1])
        )
        + 1
    )
    if continuous_account:
        if len(dates) < 2:
            raise ValueError("Missing decision before the final open")
        targets = targets.copy()
        targets.iloc[-2:] = 0.0
        change = np.union1d(change, [len(dates) - 1])
    if study.schedule != "BQS" or study.fill_at_price != "open":
        raise ValueError("This adapter requires quarterly weights and next-open execution")
    if impact is not None:
        from copy import copy

        impact = copy(impact)
        impact.multiplier = multiplier
    engine = EquityFills(
        expected_open_volume_fraction=expected_open_volume_fraction,
        fill_at=study.fill_at_price,
        max_volume_participation=participation,
        slippage=impact or FixedBpsSlippage(bps=study.slippage_bps * multiplier),
        commission=FixedBpsCommission(bps=study.commission_bps * multiplier),
    )
    book = PortfolioLedger(
        initial_cash=float(capital), instruments=symbols, contract_spec_resolver=ContractSpec.equity
    )
    sim = ExecutionSimulator(
        fill_engine=engine, ledger=book, pre_trade_risk=PreTradeRisk(max_margin_utilization=1.0)
    )
    planner = ExecutionRebalanceEngine(
        replace(policy, calendar_dates=list(dates[change])),
        dates=dates,
        instruments=symbols,
        periods_per_year=252,
        benchmark_returns=None,
    )
    executor = TargetWeightOrderExecutor(
        target_weights=targets,
        simulator=sim,
        rebalance_engine=planner,
        funding_policy=funding_policy,
    )
    inputs = {k: bars[k].loc[dates, symbols] for k in ("close", "open", "high", "low", "volume")}

    def on_bar(t: Any, b: Any, p: Any, n: float, a: Any) -> None:
        executor.on_bar(t, b, p, float(n))

    result = sim.run(
        close=inputs["close"],
        open_=inputs["open"],
        high=inputs["high"],
        low=inputs["low"],
        volume=inputs["volume"],
        on_fill=executor.on_fill,
        on_bar=on_bar,
    )
    if continuous_account and (
        engine.pending_orders or result.positions.iloc[-1].abs().gt(1e-10).any()
    ):
        raise ValueError("The final open left orders or positions in the account")
    if records is not None:
        records.append(result)
    if deferred is not None:
        deferred.extend(executor.deferred)
    if (result.cash < -1e-8).any() or not np.isfinite(result.nav).all() or result.nav.min() <= 0:
        raise ValueError("Invalid cash or NAV")
    if not np.allclose(
        result.position_values.sum(axis=1) + result.cash, result.nav, rtol=1e-12, atol=1e-7
    ):
        raise ValueError("Account reconciliation failed")
    return (
        result.nav,
        engine.fill_history,
        sum(x.status.value.lower() == "rejected" for x in engine.order_history),
    )


def audit(
    fills: list[Any], model: Impact, study: Any, bars: Any, multiplier: int = 1
) -> list[dict[str, Any]]:
    rows = []
    for f in fills:
        day, ticker = f.timestamp, f.instrument
        q = Decimal(str(f.quantity))
        opening = Decimal(str(bars["open"].at[day, ticker]))
        adv, sigma = map(lambda x: Decimal(str(x)), model.inputs(day, ticker))
        delta = opening * Decimal("0.1") * sigma * (q / adv).sqrt() * multiplier
        sign = 1 if f.side.value.lower() == "buy" else -1
        expected = opening + sign * (delta + opening * model.bps * multiplier / 10000)
        fee = q * expected * study.commission_bps * multiplier / 10000
        if abs(Decimal(str(f.fill_price)) - expected) > Decimal("1e-8") or abs(
            Decimal(str(f.commission)) - fee
        ) > Decimal("1e-6"):
            raise ValueError(f"Execution cost mismatch {ticker} {day}")
        rows.append(
            dict(
                date=str(day.date()),
                symbol=ticker,
                side=f.side.value,
                quantity=q,
                price=f.fill_price,
                commission=f.commission,
                adv=adv,
                volatility=sigma,
                participation=q / adv,
                impact_usd=q * delta,
            )
        )
    return rows
