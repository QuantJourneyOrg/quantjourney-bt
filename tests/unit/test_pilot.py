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
