# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
"""Offline research report for the local daily fundamental studies."""

import csv
import json
import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtester.portfolio.calc.exposures import volume_participation
from backtester.portfolio.calc.montecarlo import MonteCarloSimulation
from backtester.portfolio.config import resolve_risk_free_rate
from backtester.portfolio.crisis_analysis import compute_crisis_analysis, load_crisis_periods
from backtester.walkforward.statistics.aggregation import (
    bootstrap_sharpe_ci,
    paired_active_return_test,
)

Record = dict[str, Any]
TOL = Decimal("0.000001")


def rows(path: Path) -> list[dict[str, str]]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def fmt(value: Any, spec: str = ".2%") -> str:
    if value is None or pd.isna(value) or not math.isfinite(value):
        return "—"
    return format(value, spec)


def ledger(
    folder: Path, meta: Record, prices: dict[tuple[str, str], dict[str, str]], output: Path
) -> tuple[Any, Record]:
    """Rebuild the long-only opening fills independently of reported target weights."""
    config = meta["study"]
    require(config["fill_at"] == "open", "Expected opening fills")
    fills = rows(folder / "fills.csv")
    require(len(fills) == config["execution"]["fill_count"], "Blotter count mismatch")
    by_day: dict[str, list[dict[str, str]]] = defaultdict(list)
    for fill in fills:
        by_day[fill["Timestamp"]].append(fill)
    initial = Decimal(str(meta["initial_capital"]))
    cash = initial
    qty = dict.fromkeys(meta["instruments"], Decimal(0))
    ledger_rows: list[Record] = []
    position_rows: list[Record] = []
    traded = []
    for row in rows(folder / "equity_curve.csv"):
        day = row["date"]
        fees = impact = notional = Decimal(0)
        for fill in by_day.pop(day, []):
            symbol = fill["Instrument"]
            count = Decimal(fill["Quantity"])
            sign = {"buy": 1, "sell": -1}[fill["Side"].lower()]
            opening = Decimal(prices[day[:10], symbol]["open"])
            price = opening * (1 + sign * Decimal(str(config["slippage_bps"])) / 10000)
            cost = count * price * Decimal(str(config["commission_bps"])) / 10000
            require(count > 0 and abs(Decimal(fill["Price"]) - price) < TOL, "Fill price mismatch")
            require(abs(cost - Decimal(fill["TransactionCost"])) < TOL, "Commission mismatch")
            cash -= sign * count * price + cost
            qty[symbol] += sign * count
            require(qty[symbol] >= 0, "Unexpected short position")
            fees += cost
            impact += count * abs(price - opening)
            notional += count * price
            traded.append((day, symbol, count))
        marks = {
            s: q * Decimal(prices[day[:10], s]["close"]) if q else Decimal(0)
            for s, q in qty.items()
        }
        invested = sum(marks.values(), Decimal(0))
        nav = cash + invested
        require(
            cash >= 0 and nav > 0 and abs(nav - Decimal(row["net_asset_value"])) < TOL,
            "Cash or NAV reconciliation failed on " + day,
        )
        ledger_rows.append(
            dict(
                date=day,
                cash=cash,
                nav=nav,
                exposure=invested / nav,
                largest_weight=max(marks.values()) / nav,
                holdings=sum(q > 0 for q in qty.values()),
                notional=notional,
                commission=fees,
                slippage=impact,
            )
        )
        position_rows.append({"date": day, **qty})
    require(not by_day, "Fill outside price history")
    book = pd.DataFrame(ledger_rows).set_index("date")
    book.to_csv(output / "ledger.csv")
    positions = pd.DataFrame(position_rows).set_index("date")
    positions.to_csv(output / "positions.csv")
    costs = {k: sum(book[k], Decimal(0)) for k in ("commission", "slippage", "notional")}
    costs.update(initial=initial, final=nav)
    return book, dict(costs=costs, positions=positions, traded=traded)


def portfolio(
    folder: Path,
    out: Path,
    prices: dict[tuple[str, str], dict[str, str]],
    bars: Any,
    *,
    analyzer: Any,
    seed: int,
    n_sims: int,
    execution_study: Record | None = None,
) -> tuple[Record, Any, Any]:
    """Reconcile a daily next-open report against its fills and FIFO analyzer."""
    out.mkdir()
    meta = json.loads((folder / "run_metadata.json").read_text())
    if execution_study is not None:
        meta["study"] = execution_study
    book, extra = ledger(folder, meta, prices, out)
    costs = extra["costs"]
    initial = costs["initial"]
    nav = book.nav.astype(float)
    nav.index = pd.to_datetime(nav.index, utc=True)
    require(nav.index.equals(bars.index), "Price calendar differs from portfolio")
    r = pd.read_csv(folder / "equity_curve.csv", index_col=0, parse_dates=True)["return"]
    require(
        r.index.equals(nav.index)
        and np.allclose((1 + r).cumprod(), nav / float(initial), atol=1e-10, rtol=0),
        "Returns do not match NAV",
    )
    trades = analyzer.summary()
    analyzer.round_trips.to_csv(out / "round_trips.csv", index=False)
    analyzer.open_lots.to_csv(out / "open_lots.csv", index=False)
    analyzer.instrument_summary().to_csv(out / "instrument_summary.csv")
    units = extra["positions"]
    remaining = dict.fromkeys(units.columns, Decimal(0))
    for lot in analyzer.open_lots.itertuples():
        remaining[lot.instrument] += Decimal(str(lot.quantity))
    require(
        all(abs(units.iloc[-1][sym] - qty) < TOL for sym, qty in remaining.items()),
        "Open lots do not match the final holdings",
    )
    units.index = nav.index
    adv = bars["volume"].shift(1).rolling(20, min_periods=20).mean()[units.columns]
    days = volume_participation(units, adv).where(units.gt(0)) / 0.01
    days.to_csv(out / "exit_days.csv")
    participation = []
    for stamp, sym, q in extra["traded"]:
        base = adv.loc[pd.Timestamp(stamp), sym]
        participation.append(
            dict(
                date=stamp,
                symbol=sym,
                quantity=q,
                adv20=base,
                fraction=q / Decimal(str(base)) if base > 0 else None,
            )
        )
    pd.DataFrame(participation, columns=["date", "symbol", "quantity", "adv20", "fraction"]).to_csv(
        out / "participation.csv", index=False
    )
    fractions = [row["fraction"] for row in participation if row["fraction"] is not None]
    volume_days = days.max().max()
    dd = nav / nav.cummax() - 1
    monthly = (1 + r).resample(pd.offsets.MonthEnd()).prod() - 1
    monthly.to_csv(out / "monthly_returns.csv", header=["return"])
    zeros = (dd < 0).astype(int)
    underwater = zeros.groupby(zeros.eq(0).cumsum()).cumsum()
    qt = r.quantile(0.05)
    reported = json.loads((folder / "summary.json").read_text())
    rf = float(reported["risk_free_rate"])
    daily = r.iloc[1:]
    if daily.std() > 0:
        require(
            math.isclose(
                float(reported["compute_sharpe_ratio"]),
                (daily.mean() - rf / 252) / daily.std() * math.sqrt(252),
                abs_tol=1e-8,
            ),
            "Sharpe convention changed",
        )

    bounds = bootstrap_sharpe_ci(daily, n_resamples=n_sims, seed=seed, risk_free_rate=rf)
    exposure = book.exposure.astype(float)
    exposure.index = nav.index
    native = rows(folder / "metrics.csv")
    metrics = {x["metric"]: x["value"] for x in native}
    metrics["Total traded notional"] = fmt(costs["notional"], ",.2f")
    from backtester.portfolio.calc.risk import historical_es

    turnover = reported["compute_advanced_turnover"]
    require(turnover.get("source") == "fills", "Missing execution turnover")
    require(
        math.isclose(float(costs["notional"]), turnover["total_traded_notional"], rel_tol=1e-10),
        "Trade notional mismatch",
    )
    metrics["Annualized turnover from fills"] = metrics.pop("Annualized turnover")
    risk = {
        "Initial capital (USD)": fmt(initial, ",.2f"),
        "Final NAV (USD)": fmt(costs["final"], ",.2f"),
        "Net profit (USD)": fmt(costs["final"] - initial, ",.2f"),
        "Sessions": len(r),
        "Best session": fmt(r.max()),
        "Worst session": fmt(r.min()),
        "Best month": fmt(monthly.max()),
        "Worst month": fmt(monthly.min()),
        "Median session": fmt(r.median()),
        "Daily skew": fmt(r.skew(), ".3f"),
        "Daily excess kurtosis": fmt(r.kurt(), ".3f"),
        "Historical 5th percentile": fmt(qt),
        "Mean return in lower 5% tail": fmt(historical_es(daily.to_numpy())),
        "Longest time underwater (sessions)": int(underwater.max()),
        "Current time underwater (sessions)": int(underwater.iloc[-1]),
        "Current drawdown": fmt(dd.iloc[-1]),
        "Worst drawdown date": str(dd.idxmin().date()),
        "Annual risk-free rate": fmt(rf),
        "Sharpe 90% interval": " to ".join(fmt(x, ".3f") for x in bounds) if bounds else "—",
    }
    execution = {
        "Invested sessions": int(exposure.gt(0).sum()),
        "Mean gross exposure": fmt(exposure.mean()),
        "Peak gross exposure": fmt(exposure.max()),
        "Largest holding": fmt(book.largest_weight.max()),
        "Final cash (USD)": fmt(book.cash.iloc[-1], ",.2f"),
        "Final holdings": int(book.holdings.iloc[-1]),
        ("Order submission days" if execution_study is not None else "Quarterly decisions"): len(
            meta["study"]["decisions"]
        ),
        "Execution days": meta["study"]["execution"]["execution_day_count"],
        "Rejected orders": meta["study"]["execution"]["rejected_order_count"],
        "Commission (USD)": fmt(costs["commission"], ",.2f"),
        "Slippage in fill prices (USD)": fmt(costs["slippage"], ",.2f"),
        "Total execution cost (USD)": fmt(costs["commission"] + costs["slippage"], ",.2f"),
        "One-way annual turnover from fills": fmt(turnover["annualized_turnover_pct"], ".2f") + "%",
        "Largest fill / prior 20-day volume": fmt(max(fractions, default=None), ".5%"),
        "Fills without volume history": len(participation) - len(fractions),
        "Peak days to exit at 1% of volume": fmt(volume_days, ".5f"),
        "At half volume": fmt(volume_days * 2, ".5f"),
        "Position-days without volume history": int((days.isna() & units.gt(0)).sum().sum()),
    }
    lot_rows = {}
    for key, label in (
        ("total_trades", "Fills"),
        ("total_buy_trades", "Buys"),
        ("total_sell_trades", "Sells"),
        ("total_round_trips", "Closed FIFO lots"),
        ("instruments", "Instruments traded"),
    ):
        lot_rows[label] = trades[key]
    lot_rows["Open lots"] = len(analyzer.open_lots)
    for key, label, spec in (
        ("win_rate_trade", "Winning closed lots", ".2%"),
        ("profit_factor_trade", "Profit factor", ".3f"),
        ("expectancy", "Mean profit per closed lot (USD)", ",.2f"),
        ("avg_win_dollar", "Mean win (USD)", ",.2f"),
        ("avg_loss_dollar", "Mean loss (USD)", ",.2f"),
        ("largest_win", "Largest win (USD)", ",.2f"),
        ("largest_loss", "Largest loss (USD)", ",.2f"),
        ("avg_holding_days", "Mean holding days", ".2f"),
        ("median_holding_days", "Median holding days", ".2f"),
        ("avg_mfe_pct", "Mean favorable excursion", ".2%"),
        ("avg_mae_pct", "Mean adverse excursion", ".2%"),
        ("max_consecutive_wins_trade", "Longest winning streak", "d"),
        ("max_consecutive_losses_trade", "Longest losing streak", "d"),
    ):
        lot_rows[label] = fmt(trades.get(key), spec) if trades["total_round_trips"] else "—"
    sections = {
        "Engine performance": metrics,
        "Account and risk": risk,
        "Exposure, execution and liquidity": execution,
        "Trade analysis": lot_rows,
    }
    failed = [
        k for k in ("fifo_quantity_consistent", "fifo_fees_consistent") if not trades.get(k, True)
    ]
    result = dict(
        sections=sections,
        trade_summary=trades,
        execution_costs=costs,
        sharpe_interval=bounds,
        timings=meta["timings_seconds"],
        lot_warnings=failed,
    )
    return result, r, exposure


def studies(
    a: Any,
    b: Any,
    exp: Any,
    ref_exp: Any,
    out: Path,
    *,
    seed: int,
    n_sims: int,
    blocks: tuple[int, ...],
    block_sensitivity: tuple[int, ...],
    draws: int,
    confidence: float,
    benchmark_name: str = "Eligible basket",
    risk_free_rate: float | None = None,
) -> Record:
    """Compare two daily accounts on one calendar and export resampling diagnostics."""
    if (
        a.empty
        or not a.index.is_unique
        or not a.index.is_monotonic_increasing
        or any(
            not a.index.equals(s.index) or not np.isfinite(s).all() for s in (a, b, exp, ref_exp)
        )
    ):
        raise ValueError("Expected finite aligned daily inputs")
    rf = resolve_risk_free_rate(risk_free_rate)
    diff = a - b
    te = diff.std() * math.sqrt(252)
    relative = {
        f"Total return difference vs {benchmark_name}": fmt(
            ((1 + a).prod() - (1 + b).prod()) * 100, "+.2f"
        )
        + " pp",
        f"Mean daily excess return vs {benchmark_name}": fmt(diff.mean(), ".4%"),
        f"Annualized tracking error vs {benchmark_name}": fmt(te),
        f"Annualized information ratio vs {benchmark_name}": fmt(
            diff.mean() * 252 / te if te else None, ".3f"
        ),
        f"Beta to {benchmark_name}": fmt(a.cov(b) / b.var() if b.var() > 0 else None, ".3f"),
        f"Correlation with {benchmark_name}": fmt(a.corr(b), ".3f"),
        f"Sessions with daily return strictly above {benchmark_name}": fmt((a > b).mean()),
    }
    paired = []
    if len(diff) >= 20 and diff.std() > 0:
        for size in dict.fromkeys((round(math.sqrt(len(diff))), *block_sensitivity)):
            if size < len(diff):
                paired.append(
                    paired_active_return_test(
                        a, b, mean_block=size, seed=seed, draws=draws, confidence=confidence
                    )
                )
    mc = []
    for block in blocks:
        if len(a) >= block and a.std() > 0:
            model = MonteCarloSimulation(
                a, n_sims=n_sims, block_size=block, seed=seed, risk_free_rate=rf
            ).run()
            flat_paths = int(np.sum(np.ptp(model.nav_paths, axis=1) == 0))
            mc.append(dict(**model.summary, flat_paths=flat_paths, sharpe_risk_free_rate=rf))
            if block == 21:
                bands = np.percentile(model.nav_paths[:, 1:], [5, 50, 95], axis=0).T
                pd.DataFrame(bands, index=a.index, columns=["p05", "p50", "p95"]).to_csv(
                    out / "percentile_paths.csv"
                )
    events = []
    details = compute_crisis_analysis(a, b, risk_free_rate=rf)["details"]
    for period in load_crisis_periods():
        window = a.loc[str(period.start.date()) : str(period.end.date())]
        values = details.get(period.name)
        coverage = "Outside sample" if window.empty else "Insufficient sessions"
        if values:
            coverage = (
                "Partial"
                if period.start.date() < a.index[0].date() or period.end.date() > a.index[-1].date()
                else "In range"
            )
        events.append(
            dict(
                name=period.name,
                start=str(period.start.date()),
                end=str(period.end.date()),
                coverage=coverage,
                sessions=len(window),
                invested=int((exp.loc[window.index] > 0).sum()) if values else None,
                strategy=values["strategy_return"] if values else None,
                benchmark=values["benchmark_return"] if values else None,
            )
        )
    scenarios = []
    exposures = pd.DataFrame({"strategy": exp, "reference": ref_exp})
    for shock in (-0.10, -0.20, -0.30):
        scenarios.append(
            dict(
                equity_shock=shock,
                scenario="Uniform shock to final invested exposure",
                as_of=str(exp.index[-1]),
                strategy=shock * exp.iloc[-1],
                benchmark=shock * ref_exp.iloc[-1],
            )
        )
    exposures.to_csv(out / "exposures.csv")
    for name, data in (
        ("crisis", events),
        ("stress", scenarios),
        ("paired_inference", paired),
        ("monte_carlo", mc),
    ):
        pd.DataFrame(data).to_csv(out / (name + ".csv"), index=False)
    return dict(
        benchmark_name=benchmark_name,
        relative=relative,
        paired=paired,
        monte_carlo=mc,
        crisis=events,
        crisis_details=details,
        stress=scenarios,
        seed=seed,
        sharpe_draws=n_sims,
    )


def reconcile_lots(account: Path, folder: Path, close: dict[str, Decimal], costs: Record) -> Record:
    """Match whole-share fills by instrument and time, including open inventory."""
    with (folder / "round_trips.csv").open() as stream:
        closed = list(csv.DictReader(stream))
    with (folder / "open_lots.csv").open() as stream:
        lots = list(csv.DictReader(stream))
    realized = sum((Decimal(row["pnl_net"]) for row in closed), Decimal(0))
    unrealized = sum(
        (
            Decimal(row["quantity"]) * (close[row["instrument"]] - Decimal(row["entry_price"]))
            - Decimal(row["entry_cost"])
            for row in lots
        ),
        Decimal(0),
    )
    fees = sum(
        (Decimal(row["entry_cost"]) + Decimal(row.get("exit_cost", "0")) for row in closed + lots),
        Decimal(0),
    )
    from collections import Counter, defaultdict, deque

    matched: Counter[tuple[str, str, str]] = Counter()
    actual: Counter[tuple[str, str, str]] = Counter()

    def units(value: str) -> int:
        q = Decimal(value)
        require(q > 0 and q == int(q), "Expected whole shares")
        return int(q)

    inventory: dict[str, deque[tuple[str, int]]] = defaultdict(deque)
    pairs: Counter[tuple[str, str, str, int]] = Counter()
    for lot in closed + lots:
        matched[lot["instrument"], lot["entry_time"], "buy"] += units(lot["quantity"])
        if "exit_time" in lot:
            matched[lot["instrument"], lot["exit_time"], "sell"] += units(lot["quantity"])
    with (account / "fills.csv").open() as stream:
        for fill in csv.DictReader(stream):
            ticker, stamp = fill["Instrument"], fill["Timestamp"]
            count = units(fill["Quantity"])
            if fill["Side"].lower() == "buy":
                inventory[ticker].append((stamp, count))
            else:
                while count:
                    require(bool(inventory[ticker]), "sale exceeds inventory")
                    bought, available = inventory[ticker].popleft()
                    used = min(count, available)
                    pairs[ticker, bought, stamp, used] += 1
                    if available > used:
                        inventory[ticker].appendleft((bought, available - used))
                    count -= used
            actual[fill["Instrument"], fill["Timestamp"], fill["Side"].lower()] += units(
                fill["Quantity"]
            )
    expected = Counter(
        (r["instrument"], r["entry_time"], r["exit_time"], units(r["quantity"])) for r in closed
    )
    require(pairs == expected, "FIFO entry and exit mismatch")
    require(actual == matched, "FIFO quantity mismatch by date, symbol and side")

    delta = Decimal(costs["final"]) - Decimal(costs["initial"]) - realized - unrealized
    require(abs(delta) < Decimal("0.000001"), "profit mismatch")
    require(abs(fees - Decimal(costs["commission"])) < Decimal("0.000001"), "fee mismatch")
    return {
        "matched_fill_groups": len(actual),
        "verified_fifo_matches": len(closed),
        "realized_net": str(realized),
        "open_net": str(unrealized),
        "commission": str(fees),
        "residual": str(delta),
    }
