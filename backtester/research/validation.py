# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
"""Repeat each decision and execution with a bounded data window."""

from decimal import Decimal
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from backtester.portfolio.calc.attribution import compute_factor_exposures_ols
from backtester.portfolio.config import resolve_risk_free_rate
from backtester.portfolio.rebalance import RebalancePolicy
from backtester.research.capacity import Impact, audit, simulate
from backtester.research.cross_sectional import _order_scores
from backtester.walkforward.statistics.deflated_sharpe import deflated_sharpe


class Quarterly:
    """Expose the pilot hooks only to their specified price and statement history."""

    def __init__(self, study: Any, archive: Any, prices: pd.DataFrame):
        """Use an imported strategy class, dated statements and long-form daily bars."""
        self.study = study
        self.parameter = getattr(study, "validation_parameter", "slots")
        self.base = getattr(study, self.parameter), round(100 * study.reserve)
        self.archive = archive
        self.archive.require(study.required_fields)
        prices = prices.copy()
        prices["date"] = pd.to_datetime(prices.date, utc=True)
        self.bars: dict[str, Any] = {
            k: prices.pivot(index="date", columns="symbol", values=k)[study.symbols].sort_index()
            for k in ("open", "close", "high", "low", "adj_close", "volume")
        }
        self.dates = self.bars["close"].index
        for symbol in study.symbols:
            start = self.bars["close"][symbol].first_valid_index()
            if start is None or any(
                frame.loc[start:, symbol].isna().any() for frame in self.bars.values()
            ):
                raise ValueError(f"Missing listed session for {symbol}")
        self.policy = RebalancePolicy(frequency=study.schedule)
        self.panels: dict[Any, Any] = {}

    def targets(self, dates: Any, slots: int) -> Any:
        study = self.study
        i = self.dates.get_loc(dates[0])
        history = self.dates[max(0, i - 252) : self.dates.get_loc(dates[-1]) + 1]

        boundary = (history[:-1].quarter != history[1:].quarter) | (
            history[:-1].year != history[1:].year
        )
        decisions = history[:-1][boundary]
        if decisions.empty:
            raise ValueError("Include at least one quarter boundary")
        rows = []
        scored = False

        def decision_view(day: Any) -> Any:
            prefix = history[history <= day]

            def panel(when: Any, *, decision_date: Any = day) -> Any:
                from backtester.observations import _validate_decision_date

                # A caller can narrow the bound, but cannot move the study clock.
                _validate_decision_date(when, decision_date)
                _validate_decision_date(pd.DatetimeIndex([decision_date]), day)
                key = tuple(when)
                if key not in self.panels:
                    self.panels[key] = self.archive.align(when, study.symbols)
                return eligible_quotes(
                    {k: v.copy() for k, v in self.panels[key].items()}, self.bars["close"].loc[:day]
                )

            return SimpleNamespace(
                universe=SimpleNamespace(dates=prefix),
                decision_date=day,
                portfolio_data=SimpleNamespace(),
                data=SimpleNamespace(get_feature=lambda key: self.bars[key].loc[prefix].copy()),
                _rebalance_policy=self.policy,
                _fundamental_data=SimpleNamespace(source=self.archive.source),
                fundamentals_at=panel,
                required_fields=study.required_fields,
                **{self.parameter: slots},
                reserve=study.reserve,
                score_method=getattr(study, "score_method", "rank"),
                reference=False,
            )

        for day in decisions:
            view = decision_view(day)
            view.signals = study._compute_signals(view)
            scored |= not hasattr(view, "scores") or bool(view.scores.notna().any().any())
            rows.append(study._compute_weights(view).loc[[day], study.symbols])
        if not scored and self.archive.source != "empty":
            raise ValueError("No eligible observations in the study")
        weights = pd.concat(rows).reindex(dates, method="ffill", fill_value=0.0)
        if (
            not np.isfinite(weights).all().all()
            or (weights < 0).any().any()
            or (weights.sum(axis=1) > 1.00000001).any()
        ):
            raise ValueError("Invalid weight grid")
        return weights

    def execute(
        self,
        weights: Any,
        reserve: int,
        capital: Decimal | None = None,
        impact: Impact | None = None,
        multiplier: int = 1,
        participation: float | None = None,
        funding_policy: str = "conservative",
        deferred: list[dict[str, Any]] | None = None,
    ) -> Any:
        return simulate(
            self.bars,
            weights * (1 - reserve / 100),
            self.policy,
            self.study,
            self.study.initial_cash if capital is None else capital,
            impact,
            multiplier,
            participation,
            funding_policy,
            deferred,
        )


def summary(
    nav: Any, fills: Any, rejected: int, *, risk_free_rate: float | None = None
) -> dict[str, Any]:
    r = nav.pct_change(fill_method=None).iloc[1:]
    if not len(r) or not np.isfinite(r).all():
        raise ValueError("Invalid returns")
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    total = nav.iloc[-1] / nav.iloc[0] - 1
    one_way = Decimal(0)
    for fill in fills:
        amount, equity = fill.traded_notional, fill.pre_trade_nav
        if (
            amount is None
            or equity is None
            or not amount.is_finite()
            or amount < 0
            or not equity.is_finite()
            or equity <= 0
        ):
            raise ValueError("Turnover requires booked fills and positive pre-trade NAV")
        one_way += amount / (2 * equity)
    return dict(
        total=total,
        cagr=(1 + total) ** (1 / years) - 1 if len(r) >= 20 and years > 0 else None,
        reason="CAGR requires 20 sessions and a positive calendar interval"
        if len(r) < 20 or years <= 0
        else None,
        sharpe=(r.mean() - resolve_risk_free_rate(risk_free_rate) / 252) / r.std() * np.sqrt(252)
        if r.std() > 0 and r.max() > r.min()
        else None,
        drawdown=(nav / nav.cummax() - 1).min(),
        turnover=float(one_way * 252 / len(nav)),
        fills=len(fills),
        rejected=rejected,
    )


def windows(index: Any, years: int, purge: int) -> Any:
    if years < 1 or purge < 1:
        raise ValueError("Invalid training length or purge")
    for year in range(index[0].year + years, index[-1].year + 1):
        train = index[(index.year >= year - years) & (index.year < year)]
        test = index[index.year == year]
        if len(train) < years * 200 + purge or len(test) < 1:
            continue
        # The last close seeds the first order. Only next-year returns count.
        yield train[:-purge], train[-1:].append(test)


def grid(s: Quarterly, dates: Any, spec: dict[str, Any]) -> tuple[list[Any], dict[Any, Any]]:
    parameter = getattr(s, "parameter", "slots")
    key = "holdings" if parameter == "slots" else parameter
    values = spec.get(key, [])
    if (
        not values
        or (parameter != "slots" and "holdings" in spec)
        or any(type(v) is not int for v in values)
        or len(set(values)) != len(values)
        or (parameter == "slots" and min(values) < 1)
        or (parameter == "trend_sessions" and not 1 <= min(values) <= max(values) <= 252)
        or not spec["reserves_pct"]
        or len(set(spec["reserves_pct"])) != len(spec["reserves_pct"])
        or any(type(cash) is not int or not 0 <= cash < 100 for cash in spec["reserves_pct"])
    ):
        raise ValueError("Check parameter grid and cash percentages from 0 to 99")
    trials = []
    paths = {}
    if s.base[0] not in values or s.base[1] not in spec["reserves_pct"]:
        raise ValueError("Grid must include the base strategy")
    for slots in values:
        weights = s.targets(dates, slots)
        for reserve in spec["reserves_pct"]:
            start = perf_counter()
            result = s.execute(weights, reserve)
            trials.append(
                dict(
                    **{parameter: slots},
                    reserve=reserve,
                    seconds=perf_counter() - start,
                    **summary(*result),
                )
            )
            paths[slots, reserve] = result[0]
    return trials, paths


def winner(trials: list[Any], paths: dict[Any, Any], parameter: str = "slots") -> tuple[Any, float]:
    if any(t["sharpe"] is None for t in trials) or len(trials) != len(paths):
        raise ValueError("Missing or repeated grid trial")
    best = max(trials, key=lambda t: t["sharpe"])
    choice = best[parameter], best["reserve"]
    r = paths[choice].pct_change(fill_method=None).iloc[1:]
    dsr = deflated_sharpe(
        [t["sharpe"] / np.sqrt(252) for t in trials],
        n_trials=len(trials),
        n_obs=len(r),
        skewness=r.skew(),
        kurtosis=r.kurt() + 3,
    )
    return choice, dsr


def _continuous_result(
    history: Any, costs: Any, dates: Any, out: Path, label: str
) -> dict[str, Any]:
    """Reconcile the account from the cash balance at the seed close."""
    nav = history.nav
    if (
        not nav.index.equals(dates)
        or not dates.is_unique
        or not dates.is_monotonic_increasing
        or not costs.index.equals(dates)
        or not np.isfinite(costs).all()
        or costs.min() < 0
        or not np.isfinite(nav).all()
        or nav.min() <= 0
        or history.cash.min() < -1e-7
        or abs(nav.iloc[0] - history.cash.iloc[0]) > 1e-7
        or costs.iloc[0] != 0
        or not np.isfinite(history.cash).all()
        or not np.isfinite(history.positions).all().all()
        or not np.allclose(
            history.cash + history.position_values.sum(axis=1), nav, rtol=1e-12, atol=1e-7
        )
    ):
        raise ValueError("Continuous test account does not reconcile")
    report = pd.DataFrame(dict(nav=nav, cash=history.cash, cost=costs))
    report = report.join(history.positions.add_prefix("quantity_"))
    report.to_csv(out / f"continuous_{label}.csv", index_label="date")
    return dict(
        total=nav.iloc[-1] / nav.iloc[0] - 1,
        drawdown=(nav / nav.cummax() - 1).min(),
        costs=str(sum((Decimal(str(v)) for v in costs), Decimal(0))),
        sessions=len(nav) - 1,
    )


def _continuous_quarterly(
    s: Quarterly, parts: dict[str, list[Any]], dates: Any, out: Path
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for label, blocks in parts.items():
        # The last decision of each fold is the first decision of the next one.
        # Replace the old decision, while keeping the book that earned that day's return.
        targets = pd.concat(
            [frame.iloc[:-1] for frame in blocks[:-1]] + [blocks[-1]], verify_integrity=True
        )
        if not targets.index[1:].equals(dates):
            raise ValueError("Incomplete quarterly schedule")
        for close in (False, True):
            records: list[Any] = []
            try:
                _, fills, rejected = simulate(
                    s.bars,
                    targets,
                    s.policy,
                    s.study,
                    s.study.initial_cash,
                    records=records,
                    continuous_account=close,
                )
            except ValueError as exc:
                if not close:
                    raise
                result[label].update(continuous_account=None, reason=str(exc))
                continue
            costs = pd.Series(0.0, index=targets.index)
            for fill in fills:
                costs.at[fill.timestamp] += fill.commission + fill.slippage * fill.quantity
            account = records[0]
            key = f"{label}_closed" if close else label
            values = _continuous_result(account, costs, targets.index, out, key)
            values.update(fills=len(fills), rejected=rejected)
            if close:
                values.update(cash=str(account.cash.iloc[-1]), liquidation=str(costs.iloc[-1]))
                result[label]["continuous_account"] = values
            else:
                result[label] = values
    return result


async def _continuous_monthly(
    factory: Any, dates: Any, folds: list[Any], spec: dict[str, Any], out: Path
) -> dict[str, Any]:
    """One monthly ETF account. Warm-up prices inform signals but cannot supply a position."""
    from backtester.portfolio.accounting.ledger import build_weight_ledger
    from backtester.portfolio.rebalance import RebalanceEngine

    choices: dict[str, list[Any]] = {k: [] for k in ("baseline", "selected")}
    bands: dict[str, list[Any]] = {k: [] for k in choices}
    first = dates.get_loc(pd.Timestamp(folds[0]["test_start"], tz=dates.tz))
    if first < 1:
        raise ValueError("Missing out-of-sample seed close")
    timeline = dates[first - 1 :]
    for fold in folds:
        test = timeline[timeline.year == fold["year"]]
        start = dates.get_loc(test[0])
        last = dates.get_loc(test[-1])
        if str(test[0].date()) != fold["test_start"] or len(test) != fold["sessions"]:
            raise ValueError("Incomplete monthly schedule")
        bounded = dates[max(0, start - spec["warmup_sessions"]) : last + 1]
        cache = {}
        for label, value in (("baseline", spec["base"]), ("selected", fold["value"])):
            if value not in cache:
                model = factory(bounded, value)
                await model.run_strategy()
                if model._rebalance_policy.frequency != "BME" or model.cash_yield_annual:
                    raise ValueError(
                        "Continuous ETF replay requires monthly USD funds and zero cash yield"
                    )
                raw = model.instruments_data.get_feature(
                    "strategies", model.strategy_name, "weights"
                )
                invested = raw.shift(1).multiply(1.0 - model._cash_reserve(bounded), axis=0)
                cache[value] = invested.loc[test]
            choices[label].append(cache[value])
            bands[label].append(pd.Series(value, index=test))
    base = factory(dates, spec["base"])
    await base.run_strategy()
    prices = base.instruments_data.get_feature("adj_close").loc[timeline]
    returns = base._compute_accounting_returns(prices)
    result: dict[str, Any] = {}
    for label, blocks in choices.items():
        scheduled = pd.concat(blocks, verify_integrity=True)
        if not scheduled.index.equals(timeline[1:]) or not np.isfinite(scheduled).all().all():
            raise ValueError("Missing or non-finite target")
        desired = scheduled.reindex(timeline, fill_value=0.0)
        thresholds = None
        if spec["parameter"] == "drift_threshold":
            thresholds = pd.concat(bands[label], verify_integrity=True).reindex(
                timeline, fill_value=spec["base"]
            )
        account_data = getattr(base, "portfolio_data", None)
        benchmark = getattr(account_data, "benchmark_returns", None)
        if benchmark is not None:
            benchmark = benchmark.reindex(timeline)
        if base._rebalance_policy.tracking_error_threshold is not None and (
            benchmark is None or benchmark.iloc[1:].isna().any()
        ):
            raise ValueError("Missing benchmark returns for the tracking error rule")
        planner = RebalanceEngine(
            base._rebalance_policy,
            periods_per_year=getattr(account_data, "periods_per_year", 252),
            **base._rebalance_limits(prices),
        )
        weights, flags = planner.run(
            desired, returns, benchmark_returns=benchmark, drift_thresholds=thresholds
        )
        for close in (False, True):
            if close:
                if (
                    prices.isna().any().any()
                    or not np.isfinite(prices).all().all()
                    or prices.le(0).any().any()
                ):
                    result[label].update(continuous_account=None, reason="Missing ETF prices")
                    break
                weights, flags = weights.copy(), flags.copy()
                weights.iloc[-1] = 0.0
                flags.iloc[-1] = True
            account, details, _ = build_weight_ledger(
                actual_weights=weights,
                portfolio_returns=planner.portfolio_returns,
                prices=prices,
                initial_capital=base.initial_capital,
                rebalance_flags=flags,
                cost_model=base.weight_cost_model,
                contract_spec_resolver=base._contract_spec,
                settlement_currency=base.base_currency,
            )
            key = f"{label}_closed" if close else label
            values = _continuous_result(account, details.total_cost, timeline, out, key)
            if close:
                if account.positions.iloc[-1].ne(0).any():
                    raise ValueError("The final close left positions in the account")
                values.update(
                    cash=str(account.cash.iloc[-1]), liquidation=str(details.total_cost.iloc[-1])
                )
                result[label]["continuous_account"] = values
            else:
                result[label] = values
    return result


def walk(s: Quarterly, spec: dict[str, Any], out: Path) -> dict[str, Any]:
    folds = []
    training: list[dict[str, Any]] = []
    oos = []
    schedules: dict[str, list[Any]] = {"selected": [], "baseline": []}
    for train, test in windows(s.dates, spec["training_years"], spec["purge_sessions"]):
        start = perf_counter()
        trials, paths = grid(s, train, spec)
        choice, dsr = winner(trials, paths, s.parameter)
        if train[-1] >= test[0] or choice not in paths:
            raise ValueError("Invalid split")
        year = test[-1].year
        training.extend(dict(year=year, **t) for t in trials)
        series = {}
        for label, (slots, reserve) in (("selected", choice), ("baseline", s.base)):
            targets = s.targets(test, slots)
            schedules[label].append(targets * (1 - reserve / 100))
            nav, _, _ = s.execute(targets, reserve)
            if not nav.index.equals(test):
                raise ValueError("Incomplete evaluation")
            series[label] = nav.pct_change(fill_method=None).iloc[1:]
        frame = pd.DataFrame(series)
        if frame.isna().any().any():
            raise ValueError("Incomplete OOS returns")
        oos.append(frame)
        ret = (1 + frame).prod() - 1
        folds.append(
            dict(
                year=year,
                train_start=str(train[0].date()),
                train_end=str(train[-1].date()),
                seed_close=str(test[0].date()),
                test_start=str(test[1].date()),
                test_end=str(test[-1].date()),
                sessions=len(frame),
                **{s.parameter: choice[0]},
                reserve=choice[1],
                train_dsr=dsr,
                selected=ret.selected,
                baseline=ret.baseline,
                seconds=perf_counter() - start,
            )
        )
    if not folds:
        return dict(folds=[], reason="Insufficient history for a complete training window.")
    combined = pd.concat(oos, verify_integrity=True)
    pd.DataFrame(training).to_csv(out / "training.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
    combined.to_csv(out / "oos.csv", index_label="date")
    return dict(
        folds=folds,
        linked=((1 + combined).prod() - 1).to_dict(),
        sessions=len(combined),
        continuous=_continuous_quarterly(s, schedules, combined.index, out),
    )


def participation_result(
    capital: Any, cap: float, nav: Any, fills: Any, rejected: int, checked: Any, reference: Any
) -> dict[str, Any]:
    by_day: dict[tuple[str, str], Decimal] = {}
    for item in checked:
        key = (item["date"], item["symbol"])
        by_day[key] = by_day.get(key, Decimal(0)) + item["participation"]
    day, name = max(by_day, key=lambda k: by_day[k], default=("", ""))
    peak = by_day.get((day, name), Decimal(0))
    if peak > Decimal(str(cap)) + Decimal("1e-10"):
        raise ValueError("Exceeded daily gross volume budget")
    return dict(
        capital=capital,
        cap=cap,
        peak=peak,
        day=day,
        symbol=name,
        partial_fills=sum(f.remaining_qty > 0 for f in fills),
        max_relative_nav_gap=float((nav / reference - 1).abs().max()),
        **summary(nav, fills, rejected),
    )


def ladder(s: Quarterly, spec: dict[str, Any], out: Path) -> list[Any]:
    weights = s.targets(s.dates, s.base[0])
    rows = []
    records: list[dict[str, Any]] = []
    paths = {}
    constrained = []
    for cash in spec["accounts_usd"]:
        capital = Decimal(cash)
        start = perf_counter()
        model = Impact(s.bars, s.study.slippage_bps)
        result = s.execute(weights, s.base[1], capital, model)
        checked = audit(result[1], model, s.study, s.bars)
        records.extend(dict(capital=cash, **r) for r in checked)
        paths[str(cash)] = result[0]
        for cap in spec.get("participation_limits", ()):
            limited = s.execute(weights, s.base[1], capital, model, participation=cap)
            inspected = audit(limited[1], model, s.study, s.bars)
            constrained.append(
                participation_result(
                    cash, cap, limited[0], limited[1], limited[2], inspected, result[0]
                )
            )
        rows.append(
            dict(
                capital=cash,
                seconds=perf_counter() - start,
                **summary(*result),
                max_participation=max((r["participation"] for r in checked), default=None),
                commission=sum((Decimal(str(r["commission"])) for r in checked), Decimal(0)),
                impact=sum((r["impact_usd"] for r in checked), Decimal(0)),
            )
        )
    if constrained:
        pd.DataFrame(constrained).to_csv(out / "participation.csv", index=False)
    pd.DataFrame(records).to_csv(out / "fills.csv", index=False)
    pd.DataFrame(paths).to_csv(out / "equity_curve.csv", index_label="date")
    pd.DataFrame(rows).to_csv(out / "capacity.csv", index=False)
    return rows


def experiments(run: Path, primary: Path, s: Quarterly, spec: dict[str, Any]) -> dict[str, Any]:
    """Export a checked full-period grid, rolling refits, capacity and execution stress."""
    start = perf_counter()
    out = run / "validation"
    out.mkdir()
    capacity = run / "capacity"
    capacity.mkdir()
    trials, paths = grid(s, s.dates, spec)
    best, dsr = winner(trials, paths, s.parameter)
    baseline = paths[s.base]
    paired = pd.read_csv(primary / "comparison.csv", index_col=0, parse_dates=True)
    error = (baseline - paired.strategy).abs().max()
    if not baseline.index.equals(paired.index) or not error < 1e-6:
        raise ValueError(f"Daily baseline NAV mismatch {error}")
    pd.DataFrame(trials).to_csv(out / "grid.csv", index=False)
    pd.DataFrame({f"{n}_{p}": v for (n, p), v in paths.items()}).to_csv(
        out / "equity_curve.csv", index_label="date"
    )
    r = paired[["strategy", "eligible_equal_weight"]].pct_change(fill_method=None).iloc[1:]
    factors = compute_factor_exposures_ols(r[["strategy"]], r[["eligible_equal_weight"]]).loc[
        "strategy"
    ]
    beta = factors.eligible_equal_weight
    fitted = factors.alpha + beta * r.eligible_equal_weight
    attribution = dict(
        beta=beta,
        intercept=factors.alpha,
        r2=1 - ((r.strategy - fitted) ** 2).sum() / ((r.strategy - r.strategy.mean()) ** 2).sum(),
    )
    pd.DataFrame(
        dict(
            strategy=r.strategy,
            basket=beta * r.eligible_equal_weight,
            intercept=factors.alpha,
            residual=r.strategy - fitted,
        )
    ).to_csv(out / "attribution.csv", index_label="date")
    t1 = perf_counter()
    wf = walk(s, spec, out)
    t2 = perf_counter()
    sizes = ladder(s, spec, capacity)
    t3 = perf_counter()
    stress = []
    weights = s.targets(s.dates, s.base[0])
    for name, vol, volume, cost in (
        ("Double volatility", 2, 1, 1),
        ("Half volume", 1, 0.5, 1),
        ("Triple commission, spread and impact", 1, 1, 3),
    ):
        model = Impact(s.bars, s.study.slippage_bps, volume, vol, multiplier=cost)
        result = s.execute(weights, s.base[1], impact=model, multiplier=cost)
        checked = audit(result[1], model, s.study, s.bars, multiplier=cost)
        stress.append(
            dict(name=name, **summary(*result), impact=sum(x["impact_usd"] for x in checked))
        )
    pd.DataFrame(stress).to_csv(capacity / "stress.csv", index=False)
    return dict(
        selection=selection(
            pd.DataFrame({f"{n}_{p}": v for (n, p), v in paths.items()}),
            f"{s.base[0]}_{s.base[1]}",
            out,
        ),
        grid=trials,
        best=best,
        dsr=dsr,
        baseline_error=error,
        attribution=attribution,
        wf=wf,
        sizes=sizes,
        stress=stress,
        seconds=dict(
            grid=t1 - start,
            walk_forward=t2 - t1,
            capacity=t3 - t2,
            execution_stress=perf_counter() - t3,
        ),
    )


def listed_prices(
    path: Path, symbols: list[str], first: dict[str, str], start: str, end: str
) -> dict[str, Any]:
    """Accept only declared leading gaps. Validate each listed history with the engine."""
    import hashlib
    import io

    from backtester.local_data import prepare_local_data

    content = path.read_bytes()
    frame = pd.read_csv(io.BytesIO(content), float_precision="round_trip")
    if set(first) != set(symbols) or set(frame.symbol) != set(symbols):
        raise ValueError("Unexpected listed universe")
    sessions = pd.DatetimeIndex(pd.to_datetime(frame.date.unique(), utc=True)).sort_values()
    if str(sessions[0].date()) != start or str(sessions[-1].date()) != end:
        raise ValueError("Unexpected price period")
    parts = []
    for symbol in symbols:
        subset = frame.loc[frame.symbol == symbol]
        if subset.date.min() != first[symbol]:
            raise ValueError(f"Unexpected first quote for {symbol}")
        data = prepare_local_data(subset, instruments=[symbol], start=first[symbol], end=end)
        if not data["prices"].index.equals(
            sessions[sessions >= pd.Timestamp(first[symbol], tz="UTC")]
        ):
            raise ValueError(f"Missing listed session for {symbol}")
        parts.append(data)
    result = {
        k: pd.concat([p[k] for p in parts], axis=1).sort_index()
        for k in ("prices", "metrics", "parameters")
    }
    params = result["parameters"]
    for sym in symbols:
        for field in ("eligibility", "active", "is_trading_day"):
            params[sym, field] = params[sym, field].eq(True)
    result.update(
        nav=pd.Series(1.0, index=result["prices"].index, name="nav"),
        instrument_names=symbols,
        summary=dict(
            source="local_csv", instruments=len(symbols), dates=len(sessions), start=start, end=end
        ),
        local_data=dict(
            file_name=path.name,
            input_format="csv",
            sha256=hashlib.sha256(content).hexdigest(),
            sha256_basis="file_bytes",
            price_basis="Split only. No prices before first quote.",
            requested_start=start,
            requested_end=end,
            actual_start=start,
            actual_end=end,
            symbols=symbols,
            rows=len(sessions),
            first_quotes=first,
            state_initialization="Observed prices only. Cash before first trade.",
            csv_config=False,
        ),
    )
    return result


def eligible_quotes(panel: dict[str, Any], close: Any) -> dict[str, Any]:
    valid = panel["eligible"] & close.loc[panel["eligible"].index].notna()
    return {**panel, "eligible": valid}


def decision_ranks(scores: pd.DataFrame) -> pd.DataFrame:
    ordered = _order_scores(scores).sort_index(axis=1)
    return ordered.rank(axis=1, ascending=False, method="first").reindex(columns=scores.columns)


def order_history(model: Any, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Associate each execution attempt with its most recent quarterly decision."""
    orders = model.blotter.get_orders_dataframe().copy()
    trades = model.blotter.get_trades_dataframe()
    decisions = pd.DatetimeIndex(model.scores.index)
    book = model.portfolio_data
    targets = model.data.get_feature("strategies", model.strategy_name, "weights")
    if not orders.OrderID.is_unique or not trades.OrderID.isin(orders.OrderID).all():
        raise ValueError("Unmatched or duplicate order identifiers")
    if label not in ("strategy", "benchmark"):
        raise ValueError("Expected strategy or benchmark")
    orders.insert(0, "portfolio", label)
    ix = decisions.get_indexer(orders.Timestamp, method="pad")
    if (ix < 0).any():
        raise ValueError("Order precedes first decision")
    orders.insert(1, "decision", decisions.take(ix))
    orders["first_fill"] = orders.OrderID.map(trades.groupby("OrderID").Timestamp.min())
    orders["last_fill"] = orders.OrderID.map(trades.groupby("OrderID").Timestamp.max())
    if (orders.first_fill <= orders.Timestamp).any():
        raise ValueError("Expected execution after submission")
    by_order = trades.groupby("OrderID")
    for col in ("Quantity", "TransactionCost"):
        amount = by_order[col].agg(lambda a: sum((Decimal(str(x)) for x in a), Decimal(0)))
        orders[col + "_filled"] = orders.OrderID.map(amount).fillna(Decimal(0))
    if not (orders.Quantity_filled == orders.FilledQuantity.map(lambda x: Decimal(str(x)))).all():
        raise ValueError("Order quantities disagree with fills")
    rows = []
    if getattr(model, "score_method", "rank") in {
        "threshold",
        "improvement",
        "sequential",
        "confirmation",
    }:
        if not (model.scores.isna() | model.scores.isin([0, 1])).all().all():
            raise ValueError("Expected binary screen decisions")
        ranks = model.scores * np.nan
        chosen = model.scores.eq(1) if label == "strategy" else model.scores.notna()
    else:
        ranks = decision_ranks(model.scores)
        chosen = ranks.le(model.slots) if label == "strategy" else ranks.notna()
    if not chosen.equals(model.selection):
        raise ValueError("Quarterly ranks disagree with selected holdings")
    for i, day in enumerate(decisions):
        batch = orders.loc[orders.decision == day]
        end = batch.last_fill.max()
        if i + 1 < len(decisions) and pd.notna(end) and end > decisions[i + 1]:
            raise ValueError("Execution crossed the next decision")
        for symbol in model.scores.columns:
            subset = batch.loc[batch.Instrument == symbol]
            rows.append(
                dict(
                    portfolio=label,
                    decision=day,
                    symbol=symbol,
                    eligible=pd.notna(model.scores.at[day, symbol]),
                    score=model.scores.at[day, symbol],
                    rank=ranks.at[day, symbol],
                    prior_rank=ranks.at[decisions[i - 1], symbol] if i else None,
                    selected=model.selection.at[day, symbol],
                    previous_weight=book.weights.at[day, symbol],
                    target_weight=targets.at[day, symbol] * (1 - book.cash_buffer),
                    mark_date=end,
                    realized_weight=book.weights.at[end, symbol] if pd.notna(end) else None,
                    cash_usd=book.cash.loc[end] if pd.notna(end) else None,
                    attempts=len(subset),
                    rejected=(subset.Status == "rejected").sum(),
                    reason=" | ".join(subset.RejectionReason.dropna().unique()),
                    first_fill=subset.first_fill.min(),
                    last_fill=subset.last_fill.max(),
                    commission_usd=sum(subset.TransactionCost_filled, Decimal(0)),
                )
            )
    return orders, pd.DataFrame(rows)


def export_history(folder: Path, primary: Any, reference: Any) -> None:
    entries = [order_history(primary, "strategy"), order_history(reference, "benchmark")]
    for col, name in enumerate(("orders.csv", "rebalance_history.csv")):
        pd.concat([entry[col] for entry in entries]).to_csv(folder / name, index=False)


def listed_study(study: Any, prices: Path, first: dict[str, str]) -> Any:
    """Require a quote and valid statements before selection. Preserve pre-listing gaps."""
    from backtester.observations.fundamentals import FundamentalBacktester

    class ListedStudy(FundamentalBacktester):
        async def _fetch_market_data(self) -> None:
            if (
                self._granularity != "1d"
                or self.base_currency != "USD"
                or self._local_data_input != prices
            ):
                raise ValueError("Expected local daily USD prices")
            if any(self._contract_spec(s).asset_class.value != "equity" for s in self.instruments):
                raise ValueError("Only equity contracts are supported")
            self._api_response = listed_prices(
                prices,
                self.instruments,
                first,
                str(self.backtest_period.start),
                str(self.backtest_period.end),
            )
            self._source = "local_csv"
            self._local_data_metadata = self._api_response["local_data"]
            self.session_id = self.dataset_id = None
            self._validate_data_completeness_response()

        def fundamentals_at(self, dates: Any, *, decision_date: Any = None) -> dict[str, Any]:
            return eligible_quotes(
                super().fundamentals_at(dates, decision_date=decision_date),
                self.data.get_feature("adj_close"),
            )

    return type(study.__name__, (ListedStudy, study), {})


async def weight_windows(
    factory: Any, dates: Any, spec: dict[str, Any], out: Path
) -> dict[str, Any]:
    """Run each candidate on bounded training data. Seed each test with earlier prices."""
    settings = spec["values"]
    control = spec["base"]
    if len(set(settings)) != len(settings) or len(settings) < 2 or control not in settings:
        raise ValueError("Expected distinct trials including the fixed control")

    risk_free_rate = None

    async def path(index: Any, value: Any) -> Any:
        nonlocal risk_free_rate
        model = factory(index, value)
        await model.run_strategy()
        rate = resolve_risk_free_rate(getattr(model.portfolio_data, "risk_free_rate", None))
        if risk_free_rate is not None and rate != risk_free_rate:
            raise ValueError("Inconsistent risk-free rates across trials")
        risk_free_rate = rate
        if (getattr(model.portfolio_data, "stale_mark_exposure", None) or {}).get("blocked"):
            raise ValueError("Unverified valuation cannot enter a study ranking")
        nav = model.portfolio_data.net_asset_value
        if not nav.index.equals(index) or not np.isfinite(nav).all() or nav.min() <= 0:
            raise ValueError("Invalid weight replay")
        return nav

    def stats(nav: Any) -> dict[str, Any]:
        r = nav.pct_change(fill_method=None).iloc[1:]
        if len(r) < 2 or r.max() == r.min() or not r.std() > 0:
            raise ValueError("Undefined training risk")
        return dict(
            sharpe=(r.mean() - resolve_risk_free_rate(risk_free_rate) / 252)
            / r.std()
            * np.sqrt(252),
            drawdown=(nav / nav.cummax() - 1).min(),
            total=nav.iloc[-1] / nav.iloc[0] - 1,
        )

    training, folds, daily = [], [], []
    for train, test in windows(dates, spec["training_years"], spec["purge_sessions"]):
        trials = []
        year = test[-1].year
        for value in settings:
            trial = dict(year=year, value=value, **stats(await path(train, value)))
            trials.append(trial)
            training.append(trial)
        best = max(trials, key=lambda row: row["sharpe"])["value"]
        start = dates.get_loc(test[0])
        bounded = dates[max(0, start - spec["warmup_sessions"] + 1) : dates.get_loc(test[-1]) + 1]
        returns = {}
        for choice in dict.fromkeys((best, control)):
            nav = await path(bounded, choice)
            returns[choice] = nav.loc[test].pct_change(fill_method=None).iloc[1:]
        frame = pd.DataFrame(dict(selected=returns[best], baseline=returns[control]))
        if not frame.index.equals(test[1:]) or frame.isna().any().any():
            raise ValueError("Incomplete test dates")
        daily.append(frame)
        folds.append(
            dict(
                year=year,
                train_start=train[0].date().isoformat(),
                train_end=train[-1].date().isoformat(),
                test_start=test[1].date().isoformat(),
                test_end=test[-1].date().isoformat(),
                value=best,
                sessions=len(frame),
                **((1 + frame).prod() - 1).to_dict(),
            )
        )
    if not daily:
        raise ValueError("No complete windows")
    combined = pd.concat(daily, verify_integrity=True)
    pd.DataFrame(training).to_csv(out / "training.csv", index=False)
    pd.DataFrame(folds).to_csv(out / "folds.csv", index=False)
    combined.to_csv(out / "oos.csv", index_label="date")
    panel = pd.DataFrame(index=dates)
    grid_rows = []
    for value in settings:
        nav = await path(dates, value)
        panel[str(value)] = nav
        grid_rows.append(dict(value=value, **stats(nav)))
    pd.DataFrame(grid_rows).to_csv(out / "grid.csv", index=False)
    panel.to_csv(out / "equity_curve.csv", index_label="date")
    return dict(
        selection=selection(panel, str(control), out, risk_free_rate=risk_free_rate),
        folds=folds,
        grid=grid_rows,
        method="Independently initialized folds. No portfolio transition costs.",
        continuous=await _continuous_monthly(factory, dates, folds, spec, out)
        if spec.get("parameter") in {"drift_threshold", "lookback"} and spec.get("continuous")
        else None,
        linked=((1 + combined).prod() - 1).to_dict(),
    )


def weight_diagnostics(model: Any, bars: Any, sizes: list[int], out: Path) -> dict[str, Any]:
    """Reconcile close-to-close account returns and stress implied trading demand."""
    from backtester.research.analysis import studies
    from backtester.research.capacity import history

    book = model.portfolio_data
    nav = book.net_asset_value
    index = nav.index
    close = bars["close"].loc[index]
    costs = model._weight_cost_breakdown
    prices = close.pct_change(fill_method=None)
    gross = model._return_weights.mul(prices)
    if not np.isfinite(gross.iloc[1:]).all().all():
        raise ValueError("Missing daily contribution")
    prior = nav.shift(1)
    pnl = gross.mul(prior, axis=0) - costs.transaction_costs
    residual = nav.diff() - pnl.sum(axis=1)
    if not np.isfinite(residual.iloc[1:]).all() or residual.iloc[1:].abs().max() > 1e-5:
        raise ValueError(f"Unreconciled weight ledger: {residual.abs().max()}")
    reference = close["SPY"] / close["SPY"].iloc[0] * float(model.initial_capital)
    exposure = book.weights.abs().sum(axis=1)
    data = pd.DataFrame(
        dict(
            nav=nav,
            benchmark=reference,
            exposure=exposure,
            cost=costs.total_cost,
            traded=costs.trade_values.abs().sum(axis=1),
            residual=residual,
        )
    )
    data.to_csv(out / "ledger.csv", index_label="date")
    book.weights.to_csv(out / "positions.csv", index_label="date")
    costs.trade_values.to_csv(out / "implied_trades.csv", index_label="date")
    pnl.to_csv(out / "contributions.csv", index_label="date")
    contributions = pd.DataFrame(dict(net_profit=pnl.sum(), cost=costs.transaction_costs.sum()))
    contributions.to_csv(out / "instrument_summary.csv", index_label="symbol")
    returns = nav.pct_change(fill_method=None).iloc[1:]
    benchmark = reference.pct_change(fill_method=None).iloc[1:]
    study = studies(
        returns,
        benchmark,
        exposure.loc[returns.index],
        pd.Series(1.0, index=returns.index),
        out,
        benchmark_name="SPY",
        risk_free_rate=getattr(model.portfolio_data, "risk_free_rate", None),
        seed=2026,
        n_sims=2000,
        blocks=(5, 21, 63),
        block_sensitivity=(5, 10, 30),
        draws=1999,
        confidence=0.95,
    )
    adv, sigma = history(bars)
    dollar_volume = (bars["close"] * bars["volume"]).shift(1).rolling(20).mean().loc[index]
    traded = costs.trade_values.abs()
    valid = (dollar_volume > 0) & sigma.loc[index].notna() & (adv.loc[index] > 0)
    missing = int(((traded > 0) & ~valid).sum().sum())
    ratios = traded / dollar_volume.where(valid)
    sizes_out = []
    for capital in sizes:
        scale = capital / float(model.initial_capital)
        participation = ratios * scale
        impact = traded * scale * 0.1 * sigma.loc[index] * np.sqrt(participation)
        sizes_out.append(
            dict(
                capital=capital,
                peak=participation.max().max(),
                estimated_impact=impact.sum().sum(),
                missing_trades=missing,
            )
        )
    pd.DataFrame(sizes_out).to_csv(out / "capacity.csv", index=False)
    return dict(
        studies=study,
        sizes=sizes_out,
        contributions=contributions.to_dict("index"),
        residual=residual.abs().max(),
        total_cost=costs.total_cost.sum(),
        peak_exposure=exposure.max(),
    )


def selection(
    panel: pd.DataFrame, control: str, out: Path, *, risk_free_rate: float | None = None
) -> dict[str, Any]:
    """Evaluate the registered grid on daily returns and complementary half samples."""
    from itertools import combinations

    from backtester.walkforward.statistics.deflated_sharpe import probabilistic_sharpe

    if (
        control not in panel
        or len(panel.columns) < 2
        or not panel.columns.is_unique
        or not panel.index.is_unique
        or not panel.index.is_monotonic_increasing
        or len(panel) < 17
        or not np.isfinite(panel).all().all()
        or (panel <= 0).any().any()
    ):
        raise ValueError("Expected complete, aligned positive NAV paths")
    r = panel.pct_change(fill_method=None).iloc[1:]
    import hashlib

    raw = r.sort_index(axis=1)
    # Retain the control when another label has the same path.
    ordered = raw.loc[:, [control] + [label for label in raw if label != control]]
    duplicate = ordered.T.duplicated()
    r = ordered.loc[:, ~duplicate].sort_index(axis=1)
    rate = resolve_risk_free_rate(risk_free_rate)
    sr = (r.mean() - rate / 252) / r.std().where(r.max() > r.min())
    if not np.isfinite(sr).all():
        raise ValueError("Undefined daily Sharpe")
    best = sr.idxmax()
    fixed: pd.Series[float] = r[control]
    selected: pd.Series[float] = r[best]
    psr = probabilistic_sharpe(
        sr[control],
        n_obs=len(r),
        skewness=float(np.asarray(fixed.skew())),
        kurtosis=float(np.asarray(fixed.kurt())) + 3,
    )
    dsr = deflated_sharpe(
        sr.tolist(),
        n_obs=len(r),
        n_trials=len(sr),
        skewness=float(np.asarray(selected.skew())),
        kurtosis=float(np.asarray(selected.kurt())) + 3,
    )
    usable = len(r) - len(r) % 8
    split_returns = r.iloc[:usable] - rate / 252
    split_returns = split_returns.loc[:, ~split_returns.T.duplicated()]
    blocks = np.repeat(np.arange(8), usable // 8)
    partitions = []
    # Average across tied training winners. Count ranks at or below the median as overfits.
    for train in combinations(range(8), 4):
        mask = np.isin(blocks, train)
        a, b = split_returns.loc[mask], split_returns.loc[~mask]
        fit = (a.mean() / a.std().where(a.max() > a.min())).round(12)
        test = (b.mean() / b.std().where(b.max() > b.min())).round(12)
        valid = bool(
            np.isfinite(fit).all()
            and np.isfinite(test).all()
            and fit.nunique() > 1
            and test.nunique() > 1
        )
        winners = fit.eq(fit.max())
        ranks = test.rank(method="average")[winners] / (len(test) + 1)
        partitions.append(
            dict(
                train=",".join(str(i + 1) for i in train),
                winners="|".join(map(str, fit.index[winners])),
                test_rank=ranks.mean() if valid else None,
                overfit=(ranks <= 0.5).mean() if valid else None,
                strict=(ranks < 0.5).mean() if valid else None,
            )
        )
    frame = pd.DataFrame(partitions)
    frame.to_csv(out / "selection.csv", index=False)
    count = int(frame.overfit.count())
    distinct = len(r.iloc[:usable].T.drop_duplicates())
    diagnostic = float(frame.overfit.mean()) if count else None
    headline = diagnostic if distinct >= 10 and count == len(frame) else None
    raw.to_csv(out / "selection_returns.csv", index_label="date")
    matrix_hash = hashlib.sha256((out / "selection_returns.csv").read_bytes()).hexdigest()
    return dict(
        control=control,
        risk_free_rate=rate,
        winner=best,
        psr=psr,
        dsr=dsr,
        trials=len(raw.columns),
        trials_raw=len(raw.columns),
        trials_distinct=len(sr),
        unique_paths=distinct,
        pbo=headline,
        headline_pbo=headline,
        diagnostic_pbo=diagnostic,
        pbo_policy="Require 10 distinct paths and all 70 valid partitions",
        dsr_scope="within strategy only",
        matrix_sha256=matrix_hash,
        omitted_tail=len(r) - usable,
        selection_rule="8 equal blocks. Average train ties. Test rank at or below median.",
        duplicates=[str(x) for x in ordered.columns[duplicate]],
        strict_pbo_diagnostic=float(frame.strict.mean()) if count else None,
        valid=count,
        partitions=len(frame),
        observations=len(r),
    )


def benchmarks(
    nav: pd.Series, spy: pd.Series, basket: pd.Series, *, risk_free_rate: float | None = None
) -> dict[str, Any]:
    """Compare invested paths on the same calendar. Never bridge a missing close."""
    series = {"Strategy": nav, "SPY": spy, "Equal weight": basket}
    if any(
        v.empty or not v.index.is_unique or not v.index.is_monotonic_increasing
        for v in series.values()
    ):
        raise ValueError("Invalid benchmark dates")
    start = max(v.index[0] for v in series.values())
    end = min(v.index[-1] for v in series.values())
    panel = pd.concat(series, axis=1).loc[start:end]
    if len(panel) < 3 or not np.isfinite(panel).all().all() or (panel <= 0).any().any():
        raise ValueError("Incomplete benchmark coverage")
    panel["Cash"] = 1.0
    values = {}
    for name in panel:
        path = panel[name]
        r = path.pct_change(fill_method=None).iloc[1:]
        info = summary(path, [], 0, risk_free_rate=risk_free_rate)
        values[name] = dict(
            total=info["total"],
            cagr=info["cagr"],
            reason=info["reason"],
            volatility=r.std() * np.sqrt(252),
            sharpe=info["sharpe"],
            drawdown=info["drawdown"],
        )
    return dict(start=str(start.date()), end=str(end.date()), sessions=len(panel), values=values)


def execution_account(
    model: Any,
    bars: Any,
    folder: Path,
    seed: int,
    n_sims: int,
) -> dict[str, Any]:
    """Check all submitted orders, open prices, fees and daily holdings."""
    from backtester.portfolio.calc.round_trips import RoundTripAnalyzer
    from backtester.research.analysis import portfolio, reconcile_lots

    orders = model.blotter.get_orders_dataframe().copy()
    trades = model.blotter.get_trades_dataframe()
    dates = bars["close"].index
    if (
        orders.empty
        or trades.empty
        or not orders.OrderID.is_unique
        or not trades.OrderID.isin(orders.OrderID).all()
    ):
        raise ValueError("Missing or duplicate execution records")
    lookup = orders.set_index("OrderID")
    submitted = trades.OrderID.map(lookup.Timestamp)
    ix = dates.get_indexer(submitted)
    if (
        (ix < 0).any()
        or (ix + 1 >= len(dates)).any()
        or not (dates[ix + 1] == trades.Timestamp).all()
    ):
        raise ValueError("Expected next-session fills")
    for key in ("Side", "Instrument"):
        if not (trades[key] == trades.OrderID.map(lookup[key])).all():
            raise ValueError("Fill and order disagree")
    qty = trades.groupby("OrderID").Quantity.sum()
    if not (orders.OrderID.map(qty).fillna(0) == orders.FilledQuantity).all():
        raise ValueError("Invalid filled quantity")
    orders["first_fill"] = orders.OrderID.map(trades.groupby("OrderID").Timestamp.min())
    orders.to_csv(folder / "orders.csv", index=False)
    targets = model.data.get_feature("strategies", model.strategy_name, "weights")
    days = pd.DatetimeIndex(orders.Timestamp.unique()).sort_values()
    history = (
        targets.loc[days]
        .stack()
        .rename("target")
        .rename_axis(["Timestamp", "Instrument"])
        .reset_index()
    )
    history.merge(orders, how="left", on=["Timestamp", "Instrument"]).to_csv(
        folder / "rebalance_history.csv", index=False
    )
    model.blotter.save_trades_to_csv(str(folder / "fills.csv"))
    study = dict(
        fill_at="open",
        commission_bps=1,
        slippage_bps=0,
        decisions=days,
        execution=dict(
            fill_count=len(trades),
            execution_day_count=trades.Timestamp.nunique(),
            rejected_order_count=int(orders.Status.str.lower().eq("rejected").sum()),
        ),
    )
    prices = {
        (str(d.date()), sym): dict(open=str(op), close=str(cl))
        for d, opens, closes in zip(
            dates, bars["open"].to_numpy(), bars["close"].to_numpy(), strict=True
        )
        for sym, op, cl in zip(bars["close"].columns, opens, closes, strict=True)
    }
    r = pd.read_csv(folder / "equity_curve.csv", index_col=0, parse_dates=True)["return"]
    analyzer = RoundTripAnalyzer(
        trades,
        r,
        initial_capital=model.initial_capital,
        prices=pd.concat(bars, axis=1).swaplevel(axis=1),
        fill_at="open",
    )
    out = folder / "diagnostics"
    account, _, _ = portfolio(
        folder,
        out,
        prices,
        pd.concat(bars, axis=1),
        analyzer=analyzer,
        seed=seed,
        n_sims=n_sims,
        execution_study=study,
    )
    close = {s: Decimal(str(v)) for s, v in bars["close"].iloc[-1].items()}
    account["lot_reconciliation_usd"] = reconcile_lots(
        folder, out, close, account["execution_costs"]
    )
    account["rejections"] = (
        orders.loc[orders.Status.str.lower() == "rejected", "RejectionReason"]
        .fillna("Unspecified")
        .value_counts()
        .to_dict()
    )
    account["orders"] = len(orders)
    return account


async def execution_study(
    factory: Any,
    bars: Any,
    sizes: list[int],
    root: Path,
    *,
    seed: int,
    n_sims: int,
    participation_limits: tuple[float, ...] = (),
) -> dict[str, Any]:
    """Run the same price-only strategy with weights, funded orders and lagged impact."""
    from backtester.execution.commission import FixedBpsCommission
    from backtester.research.capacity import EquityFills

    dates = bars["close"].index
    if any(
        not v.index.equals(dates) or not v.columns.equals(bars["close"].columns)
        for v in bars.values()
    ):
        raise ValueError("Mismatched execution bars")
    fast = factory(orders=False)
    await fast.run_strategy()
    model = factory(orders=True, report=True)
    await model.run_strategy()
    folder = root / model.strategy_name
    account = execution_account(model, bars, folder, seed, n_sims)
    paths = {
        "weights": fast.portfolio_data.net_asset_value,
        "orders": model.portfolio_data.net_asset_value,
    }
    out = root / "capacity"
    out.mkdir()
    constrained = []
    records: list[dict[str, Any]] = []
    ladder_rows = []
    stress = []
    for capital, name, volume, vol, fee in [(x, "Base", 1, 1, 1) for x in sizes] + [
        (int(model.initial_capital), "Double volatility", 1, 2, 1),
        (int(model.initial_capital), "Half volume", 0.5, 1, 1),
        (int(model.initial_capital), "Triple commission", 1, 1, 3),
    ]:
        start = perf_counter()
        trial = factory(orders=True, capital=capital)
        impact = Impact(bars, 0, volume, vol)
        engine = EquityFills(
            fill_at="open", slippage=impact, commission=FixedBpsCommission(bps=fee)
        )
        trial.fill_engine = engine
        await trial.run_strategy()
        book = trial.portfolio_data
        nav = book.net_asset_value
        if not nav.index.equals(dates) or nav.min() <= 0 or not engine.fill_history:
            raise ValueError("Incomplete impact run")
        rejected = sum(x.status.value.lower() == "rejected" for x in engine.order_history)
        checked = audit(engine.fill_history, impact, SimpleNamespace(commission_bps=fee), bars)
        paths[str(capital) if name == "Base" else name] = nav
        info = dict(
            capital=capital,
            seconds=perf_counter() - start,
            **summary(
                nav,
                engine.fill_history,
                rejected,
                risk_free_rate=getattr(model.portfolio_data, "risk_free_rate", None),
            ),
            max_participation=max(r["participation"] for r in checked),
            commission=sum((Decimal(str(r["commission"])) for r in checked), Decimal(0)),
            impact=sum((r["impact_usd"] for r in checked), Decimal(0)),
        )
        records.extend(dict(capital=capital, scenario=name, **r) for r in checked)
        if name == "Base":
            ladder_rows.append(info)
            for cap in participation_limits:
                limited = factory(orders=True, capital=capital)
                limited_engine = EquityFills(
                    fill_at="open",
                    slippage=impact,
                    commission=FixedBpsCommission(bps=fee),
                    max_volume_participation=cap,
                )
                limited.fill_engine = limited_engine
                await limited.run_strategy()
                done = limited_engine.fill_history
                rejected = sum(
                    o.status.value.lower() == "rejected" for o in limited_engine.order_history
                )
                inspected = audit(done, impact, SimpleNamespace(commission_bps=fee), bars)
                constrained.append(
                    participation_result(
                        capital,
                        cap,
                        limited.portfolio_data.net_asset_value,
                        done,
                        rejected,
                        inspected,
                        nav,
                    )
                )
        else:
            stress.append(dict(name=name, **info))
    pd.DataFrame(records).to_csv(out / "fills.csv", index=False)
    pd.DataFrame(paths).to_csv(out / "equity_curve.csv", index_label="date")
    if constrained:
        pd.DataFrame(constrained).to_csv(out / "participation.csv", index=False)
    pd.DataFrame(ladder_rows).to_csv(out / "capacity.csv", index=False)
    pd.DataFrame(stress).to_csv(out / "stress.csv", index=False)
    return dict(
        account=account,
        report=model.strategy_name,
        sizes=ladder_rows,
        stress=stress,
        control={
            k: float(v.iloc[-1] / v.iloc[0] - 1)
            for k, v in paths.items()
            if k in ("weights", "orders")
        },
    )
