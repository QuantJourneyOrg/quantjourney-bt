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
from backtester.portfolio.rebalance import RebalancePolicy
from backtester.research.capacity import Impact, audit, simulate
from backtester.research.cross_sectional import _order_scores
from backtester.walkforward.statistics.deflated_sharpe import deflated_sharpe


class Quarterly:
    """Expose the pilot hooks only to their specified price and statement history."""

    def __init__(self, study: Any, archive: Any, prices: pd.DataFrame):
        """Use an imported strategy class, dated statements and long-form daily bars."""
        self.study = study
        self.base = study.slots, round(100 * study.reserve)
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

        def panel(when: Any) -> Any:
            key = tuple(when)
            if key not in self.panels:
                self.panels[key] = self.archive.align(when, study.symbols)
            return eligible_quotes(
                {k: v.copy() for k, v in self.panels[key].items()}, self.bars["close"]
            )

        view = SimpleNamespace(
            universe=SimpleNamespace(dates=history),
            portfolio_data=SimpleNamespace(),
            data=SimpleNamespace(get_feature=lambda key: self.bars[key].loc[history]),
            _rebalance_policy=self.policy,
            _fundamental_data=self.archive,
            fundamentals_at=panel,
            required_fields=study.required_fields,
            slots=slots,
            reserve=study.reserve,
            score_method=getattr(study, "score_method", "rank"),
            reference=False,
        )
        view.signals = study._compute_signals(view)
        weights = study._compute_weights(view).loc[dates, study.symbols]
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
    ) -> Any:
        return simulate(
            self.bars,
            weights * (1 - reserve / 100),
            self.policy,
            self.study,
            self.study.initial_cash if capital is None else capital,
            impact,
            multiplier,
        )


def summary(nav: Any, fills: Any, rejected: int) -> dict[str, Any]:
    r = nav.pct_change(fill_method=None).iloc[1:]
    if not len(r) or not np.isfinite(r).all():
        raise ValueError("Invalid returns")
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    total = nav.iloc[-1] / nav.iloc[0] - 1
    notional = sum(
        (Decimal(str(f.fill_price)) * Decimal(str(f.quantity)) for f in fills), Decimal(0)
    )
    return dict(
        total=total,
        cagr=(1 + total) ** (1 / years) - 1,
        sharpe=r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else None,
        drawdown=(nav / nav.cummax() - 1).min(),
        turnover=float(notional / Decimal(str(nav.mean()))) / 2 / years,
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
    if (
        not spec["holdings"]
        or not spec["reserves_pct"]
        or any(type(slot) is not int or slot < 1 for slot in spec["holdings"])
        or any(type(cash) is not int or not 0 <= cash < 100 for cash in spec["reserves_pct"])
    ):
        raise ValueError("Expected positive slots and cash percentages from 0 to 99")
    trials = []
    paths = {}
    for slots in spec["holdings"]:
        weights = s.targets(dates, slots)
        for reserve in spec["reserves_pct"]:
            start = perf_counter()
            result = s.execute(weights, reserve)
            trials.append(
                dict(
                    slots=slots, reserve=reserve, seconds=perf_counter() - start, **summary(*result)
                )
            )
            paths[slots, reserve] = result[0]
    return trials, paths


def winner(trials: list[Any], paths: dict[Any, Any]) -> tuple[Any, float]:
    if any(t["sharpe"] is None for t in trials) or len(trials) != len(paths):
        raise ValueError("Missing or repeated grid trial")
    best = max(trials, key=lambda t: t["sharpe"])
    choice = best["slots"], best["reserve"]
    r = paths[choice].pct_change(fill_method=None).iloc[1:]
    dsr = deflated_sharpe(
        [t["sharpe"] / np.sqrt(252) for t in trials],
        n_trials=len(trials),
        n_obs=len(r),
        skewness=r.skew(),
        kurtosis=r.kurt() + 3,
    )
    return choice, dsr


def walk(s: Quarterly, spec: dict[str, Any], out: Path) -> dict[str, Any]:
    folds = []
    training: list[dict[str, Any]] = []
    oos = []
    for train, test in windows(s.dates, spec["training_years"], spec["purge_sessions"]):
        start = perf_counter()
        trials, paths = grid(s, train, spec)
        choice, dsr = winner(trials, paths)
        if train[-1] >= test[0] or choice not in paths:
            raise ValueError("Invalid split")
        year = test[-1].year
        training.extend(dict(year=year, **t) for t in trials)
        series = {}
        for label, (slots, reserve) in (("selected", choice), ("baseline", s.base)):
            nav, _, _ = s.execute(s.targets(test, slots), reserve)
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
                slots=choice[0],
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
    return dict(folds=folds, linked=((1 + combined).prod() - 1).to_dict(), sessions=len(combined))


def ladder(s: Quarterly, spec: dict[str, Any], out: Path) -> list[Any]:
    weights = s.targets(s.dates, s.base[0])
    rows = []
    records: list[dict[str, Any]] = []
    paths = {}
    for cash in spec["accounts_usd"]:
        capital = Decimal(cash)
        start = perf_counter()
        model = Impact(s.bars, s.study.slippage_bps)
        result = s.execute(weights, s.base[1], capital, model)
        checked = audit(result[1], model, s.study, s.bars)
        records.extend(dict(capital=cash, **r) for r in checked)
        paths[str(cash)] = result[0]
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
    best, dsr = winner(trials, paths)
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
        ("Triple costs", 1, 1, 3),
    ):
        model = Impact(s.bars, s.study.slippage_bps * cost, volume, vol)
        result = s.execute(weights, s.base[1], impact=model, multiplier=cost)
        checked = audit(result[1], model, s.study, s.bars, multiplier=cost)
        stress.append(
            dict(name=name, **summary(*result), impact=sum(x["impact_usd"] for x in checked))
        )
    pd.DataFrame(stress).to_csv(capacity / "stress.csv", index=False)
    return dict(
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

        def fundamentals_at(self, dates: Any) -> dict[str, Any]:
            return eligible_quotes(
                super().fundamentals_at(dates), self.data.get_feature("adj_close")
            )

    return type(study.__name__, (ListedStudy, study), {})
