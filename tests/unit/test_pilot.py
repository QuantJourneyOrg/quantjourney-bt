# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
import pytest


def test_listing_gaps_stop_at_first_quote(tmp_path):
    import pandas as pd

    from backtester.research.validation import eligible_quotes, listed_prices

    dates = ["2005-01-03", "2005-01-04", "2005-01-05"]
    first = {"AAPL": dates[0], "ANET": dates[1]}
    path = tmp_path / "prices.csv"
    quotes = pd.DataFrame(
        [
            dict(symbol=s, date=d, open=1, high=1, low=1, close=1, adj_close=1, volume=1)
            for s, start in first.items()
            for d in dates
            if d >= start
        ]
    )
    quotes.to_csv(path, index=False)
    payload = listed_prices(path, list(first), first, dates[0], dates[-1])
    close = payload["prices"].xs("close", axis=1, level=1)
    assert pd.isna(close.ANET.iloc[0])
    panel = {"eligible": pd.DataFrame(True, index=close.index, columns=close.columns)}
    assert eligible_quotes(panel, close)["eligible"].ANET.tolist() == [False, True, True]
    for index in (1, 4):
        quotes.drop(index).to_csv(path, index=False)
        with pytest.raises(ValueError):
            listed_prices(path, list(first), first, dates[0], dates[-1])


def test_order_history_reconciles_retry_with_original_decision():
    from types import SimpleNamespace

    import pandas as pd

    from backtester.research.validation import order_history

    days = pd.to_datetime(["2025-06-30", "2025-07-01", "2025-07-02"], utc=True)
    scores = pd.DataFrame({"A": [1.0]}, index=days[:1])
    orders = pd.DataFrame(
        dict(
            OrderID=["deny", "retry"],
            Timestamp=days[:2],
            Instrument=["A", "A"],
            Status=["rejected", "filled"],
            RejectionReason=["margin", None],
            FilledQuantity=[0, 2],
        )
    )
    trades = pd.DataFrame(
        dict(OrderID=["retry"], Timestamp=days[2:], Quantity=[2], TransactionCost=["0.1"])
    )
    model = SimpleNamespace(
        scores=scores,
        selection=scores.notna(),
        strategy_name="study",
        slots=3,
        reserve=0.05,
        commission_bps=1,
        slippage_bps=5,
        fill_at_price="open",
        data=SimpleNamespace(get_feature=lambda *_: scores / 3),
        portfolio_data=SimpleNamespace(
            weights=pd.DataFrame({"A": [0.0, 0.0, 0.31]}, index=days),
            cash_buffer=0.05,
            cash=pd.Series([100, 100, 69], index=days),
        ),
        blotter=SimpleNamespace(
            get_orders_dataframe=lambda: orders, get_trades_dataframe=lambda: trades
        ),
    )
    register, history = order_history(model, "strategy")
    assert register.decision.tolist() == [days[0], days[0]]
    assert history.iloc[0].reason == "margin" and history.iloc[0].attempts == 2
    assert history.iloc[0].mark_date == days[2]
    assert history.iloc[0].realized_weight == 0.31
    trades.loc[0, "Quantity"] = 1
    with pytest.raises(ValueError, match="quantities"):
        order_history(model, "strategy")
    trades.loc[0, "Timestamp"] = days[1]
    with pytest.raises(ValueError, match="after submission"):
        order_history(model, "strategy")


def test_decision_ranks_match_w45_june_2025_tie():
    import pandas as pd

    from backtester.research.cross_sectional import top_n
    from backtester.research.validation import decision_ranks

    scores = pd.DataFrame(
        [[0.8055555555555557, 0.8055555555555555, 0.9444444444444445, 0.8055555555555555]],
        columns=["GOOGL", "ANET", "AMD", "ADBE"],
    )
    ranks = decision_ranks(scores)
    assert ranks.iloc[0].tolist() == [4, 3, 1, 2]
    assert ranks.le(3).equals(top_n(scores, 3))


def test_impact_uses_only_completed_sessions():
    import pandas as pd

    from backtester.research.capacity import Impact

    days = pd.bdate_range("2025-01-02", periods=22, tz="UTC")
    bars = {k: pd.DataFrame({"A": range(1, 23)}, index=days) for k in ("close", "volume")}
    model = Impact(bars, 5)
    with pytest.raises(ValueError, match="No prior"):
        model.inputs(days[-2], "A")
    prior = model.inputs(days[-1], "A")
    assert prior[0] == 11.5
    for frame in bars.values():
        frame.iloc[-1, 0] = 10000
    assert Impact(bars, 5).inputs(days[-1], "A") == prior
    with pytest.raises(ValueError):
        Impact(bars, 5, volume=0)


def test_purge_separates_fit_and_next_year_returns():
    import pandas as pd

    from backtester.research.validation import windows

    index = pd.bdate_range("2024-01-01", "2025-01-10", tz="UTC")
    train, replay = next(windows(index, 1, 5))
    assert train.equals(index[index.year == 2024][:-5])
    assert replay[0] == index[index.year == 2024][-1]
    assert replay[1:].equals(index[index.year == 2025])


def test_grid_rejects_all_cash_before_simulation():
    from backtester.research.validation import grid

    with pytest.raises(ValueError, match="cash"):
        grid(None, None, {"holdings": [3], "reserves_pct": [100]})


def test_binary_screen_records_no_artificial_ranks():
    from types import SimpleNamespace

    import pandas as pd

    from backtester.research.validation import order_history

    days = pd.to_datetime(["2025-03-31", "2025-04-01"], utc=True)
    scores = pd.DataFrame({"A": [0.0], "B": [1.0], "C": [0.0]}, index=days[:1])
    orders = pd.DataFrame(
        dict(
            OrderID=["b"],
            Timestamp=days[:1],
            Instrument=["B"],
            Status=["filled"],
            RejectionReason=[None],
            FilledQuantity=[1],
        )
    )
    trades = pd.DataFrame(
        dict(OrderID=["b"], Timestamp=days[1:], Quantity=[1], TransactionCost=["0.1"])
    )
    model = SimpleNamespace(
        scores=scores,
        selection=scores.eq(1),
        score_method="threshold",
        strategy_name="filter",
        data=SimpleNamespace(get_feature=lambda *_: scores),
        portfolio_data=SimpleNamespace(
            weights=scores.reindex(days, method="ffill"),
            cash_buffer=0.05,
            cash=pd.Series([100, 5], index=days),
        ),
        blotter=SimpleNamespace(
            get_orders_dataframe=lambda: orders.copy(), get_trades_dataframe=lambda: trades
        ),
    )
    _, decisions = order_history(model, "strategy")
    assert decisions["rank"].isna().all()
    assert decisions.loc[decisions.selected, "symbol"].tolist() == ["B"]
    model.selection = scores.notna()
    with pytest.raises(ValueError, match="selected holdings"):
        order_history(model, "strategy")


def test_screen_grid_rejects_slots_and_missing_control():
    from types import SimpleNamespace

    from backtester.research.validation import grid

    model = SimpleNamespace(parameter="growth_floor_pct", base=(0, 5))
    with pytest.raises(ValueError, match="parameter"):
        grid(model, None, {"holdings": [2, 3, 4], "reserves_pct": [5]})
    with pytest.raises(ValueError, match="base strategy"):
        grid(model, None, {"growth_floor_pct": [1, 2], "reserves_pct": [5]})


@pytest.mark.asyncio
async def test_weight_fold_uses_training_only(tmp_path):
    from types import SimpleNamespace

    import pandas as pd

    from backtester.research.validation import weight_windows

    dates = pd.bdate_range("2023-01-02", "2024-12-31", tz="UTC")

    def factory(index, value):
        async def run():
            pass

        r = pd.Series([0.002 if i % 2 else -0.001 for i in range(len(index))], index=index)
        if value == 2:
            r = r.where(r.index.year == 2023, r - 0.01) + 0.001
        return SimpleNamespace(
            run_strategy=run, portfolio_data=SimpleNamespace(net_asset_value=(1 + r).cumprod())
        )

    spec = dict(training_years=1, purge_sessions=5, base=1, values=[1, 2], warmup_sessions=21)
    result = await weight_windows(factory, dates, spec, tmp_path)
    assert result["folds"][0]["value"] == 2
    assert result["linked"]["selected"] < result["linked"]["baseline"]
    assert result["folds"][0]["sessions"] == (dates.year == 2024).sum()
    with pytest.raises(ValueError, match="distinct"):
        await weight_windows(factory, dates, dict(spec, values=[1, 1]), tmp_path)


def test_selection_ties_and_disjoint_blocks(tmp_path):
    import pandas as pd

    from backtester.research.validation import selection

    # A and B have opposite performance in each block.
    dates = pd.bdate_range("2020-01-01", periods=81, tz="UTC")
    r = pd.Series(
        [0] + [0.01 * (-1) ** i + 0.002 * (1 if i < 40 else -1) for i in range(80)], index=dates
    )
    a = (1 + r).cumprod()
    b = (1 - r).cumprod()
    panel = pd.DataFrame(dict(a=a, b=b))
    report = selection(panel, "a", tmp_path)
    assert report["valid"] == 34 and report["partitions"] == 70 and report["diagnostic_pbo"] == 1
    assert report["pbo"] is report["headline_pbo"] is None
    assert 0 < report["dsr"] < 1 and 0 < report["psr"] < 1
    tied = selection(panel.assign(b=a), "a", tmp_path)
    assert tied["pbo"] is None and tied["unique_paths"] == 1
    assert len(pd.read_csv(tmp_path / "selection.csv")) == 70
    with pytest.raises(ValueError, match="complete"):
        selection(panel.assign(b=b.shift()), "a", tmp_path)


def test_same_window_benchmark_excludes_unavailable_history():
    import pandas as pd

    from backtester.research.validation import benchmarks

    nav = pd.Series([1, 100, 101, 110], index=pd.bdate_range("2024-01-01", periods=4))
    result = benchmarks(nav, nav.iloc[1:], nav)
    assert result["sessions"] == 3 and result["values"]["Strategy"]["total"] == pytest.approx(0.10)
    assert result["values"]["Cash"]["sharpe"] is None
    with pytest.raises(ValueError, match="coverage"):
        benchmarks(nav, nav.iloc[[0, 1, 3]], nav)


def test_reconcile_one_sale_matches_two_lots(tmp_path):
    from backtester.research.analysis import reconcile_lots

    (tmp_path / "fills.csv").write_text(
        "Instrument,Timestamp,Side,Quantity\nA,1,buy,2\nA,2,buy,3\nA,3,sell,5\n"
    )
    (tmp_path / "round_trips.csv").write_text(
        "instrument,entry_time,exit_time,quantity,pnl_net,entry_cost,exit_cost\nA,1,3,2,1,0,0\nA,2,3,3,2,0,0\n"
    )
    (tmp_path / "open_lots.csv").write_text(
        "instrument,entry_time,quantity,entry_price,entry_cost\n"
    )
    costs = dict(initial="100", final="103", commission="0")
    assert reconcile_lots(tmp_path, tmp_path, {}, costs)["verified_fifo_matches"] == 2
    with pytest.raises(ValueError, match="profit"):
        reconcile_lots(tmp_path, tmp_path, {}, dict(costs, final="104"))


def test_continuous_schedule_preserves_holdings_across_refits(tmp_path):
    from decimal import Decimal
    from types import SimpleNamespace

    import pandas as pd

    from backtester.portfolio.rebalance import RebalancePolicy
    from backtester.research.validation import _continuous_quarterly

    dates = pd.to_datetime(["2023-12-29", "2024-01-02", "2024-12-31", "2025-01-02"], utc=True)
    prices = pd.DataFrame(1.0, index=dates, columns=["A", "B"])
    s = SimpleNamespace(
        bars={k: prices for k in ("open", "close", "high", "low", "volume")},
        policy=RebalancePolicy(frequency="BQS"),
        study=SimpleNamespace(
            initial_cash=Decimal(1000),
            schedule="BQS",
            fill_at_price="open",
            commission_bps=1,
            slippage_bps=0,
        ),
    )
    a = prices.copy()
    a["A"] = 0.4
    a["B"] = 0.0
    b = a[["B", "A"]].copy()
    b.columns = ["A", "B"]
    cases = {"fixed": [a.iloc[:3], a.iloc[2:]], "changed": [a.iloc[:3], b.iloc[2:]], "single": [a]}
    result = _continuous_quarterly(s, cases, dates[1:], tmp_path)
    assert result["single"] == result["fixed"]
    assert Decimal(result["changed"]["costs"]) > Decimal(result["fixed"]["costs"])
    assert result["changed"]["total"] < result["fixed"]["total"]
    state = pd.read_csv(tmp_path / "continuous_changed.csv")
    assert state.quantity_A.iloc[2] > 0 and state.quantity_A.iloc[-1] == 0
    assert state.quantity_B.iloc[-1] > 0


def test_dated_drift_band_uses_current_session():
    import pandas as pd

    from backtester.portfolio.rebalance import RebalanceEngine, RebalancePolicy

    dates = pd.bdate_range("2024-01-02", periods=4)
    target = pd.DataFrame({"A": [0.0, 0.5, 0.55, 0.55]}, index=dates)
    planner = RebalanceEngine(RebalancePolicy(frequency=None, drift_threshold=0.1))
    bands = pd.Series([0.1, 0.1, 0.1, 0.01], index=dates)
    _, flags = planner.run(target, target * 0, drift_thresholds=bands)
    assert flags.iloc[1:].tolist() == [True, False, True]
    with pytest.raises(ValueError, match="complete dated drift"):
        planner.run(target, target * 0, drift_thresholds=bands.iloc[1:])
