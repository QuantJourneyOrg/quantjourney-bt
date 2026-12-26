# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

import numpy as np
import pandas as pd
import pytest

from backtester.research import cross_sectional as cs


def test_filter_rank_ties_and_cash():
    x = pd.DataFrame([[1, 1, np.nan, 0], [np.nan, np.nan, np.nan, 2]], columns=list("BACD"))
    assert cs.top_n(x, 1).iloc[0].to_dict() == {"A": True, "B": False, "C": False, "D": False}
    assert cs.bottom_n(x, 1).iloc[0].D
    assert cs.rank(x).iloc[0].B == pytest.approx(2.5 / 3)
    assert cs.rank(x, higher_is_better=False).iloc[0].D == 1
    assert cs.equal_weight(cs.top_n(x, 3), slots=3).sum(axis=1).tolist() == pytest.approx(
        [1, 1 / 3]
    )
    with pytest.raises(ValueError):
        cs.equal_weight(cs.top_n(x, 2), slots=1)
    with pytest.raises(ValueError):
        cs.combine(x, x.iloc[:, ::-1])
    assert pd.isna(cs.combine(x, x.fillna(0)).iloc[0].C)


def test_dispersion_sector_and_outcomes():
    x = pd.DataFrame([[1, 2, 3, 4], [1, 1, 1, 1]])
    assert cs.winsorize(x, 0.25).iloc[0].tolist() == [1.75, 2, 3, 3.25]
    assert cs.zscore(x).iloc[1].isna().all()
    sectors = pd.DataFrame([["a", "a", "b", None], ["a", "b", "a", "b"]])
    centered = cs.sector_neutralize(x, sectors)
    assert centered.iloc[0, :3].tolist() == [-0.5, 0.5, 0]
    assert pd.isna(centered.iloc[0, 3])
    y = pd.DataFrame([[4, 3, 2, 1], [1, 2, 3, 4]])
    assert cs.rank_ic(x.iloc[:1], y.iloc[:1]).iloc[0] == pytest.approx(-1)
    y.iloc[0, 3] = np.nan
    result = cs.quantile_returns(x, y, 2)
    assert result.iloc[0, 0] == 3.5 and pd.isna(result.iloc[0, 1])


def test_roundoff_in_average_ranks_does_not_break_ties():
    # The same fractions in a different order can sum to slightly different scores.
    parts = [
        pd.DataFrame([[a, b]], columns=["A", "B"]) for a, b in [(0.3, 0.1), (0.2, 0.2), (0.1, 0.3)]
    ]
    scores = cs.combine(*parts)
    assert cs.top_n(scores, 1).iloc[0].to_dict() == {"A": True, "B": False}
    assert cs.bottom_n(scores, 1).iloc[0].to_dict() == {"A": True, "B": False}
    tiny = pd.DataFrame([[1e-18, 2e-18]], columns=["A", "B"])
    assert cs.top_n(tiny, 1).iloc[0].B


def test_membership_cutoff_and_revision():
    dates = pd.date_range("2024-01-01", periods=5, tz="UTC")
    history = pd.DataFrame(
        {
            "asset_id": ["A", "A", "B"],
            "effective_from": [dates[0], dates[0], dates[2]],
            "effective_to": [None, dates[2], dates[4]],
            "knowledge_from": [dates[0], dates[2], dates[0]],
            "knowledge_to": [dates[2], None, None],
        }
    )
    mask = cs.membership_mask(history, dates, ["A", "B"])
    assert mask.A.tolist() == [False, True, True, False, False]
    assert mask.B.tolist() == [False, False, True, True, False]
    initial = history.iloc[[0, 2]].copy()
    initial["knowledge_to"] = None
    pd.testing.assert_frame_equal(mask.iloc[:3], cs.membership_mask(initial, dates[:3], ["A", "B"]))
    with pytest.raises(ValueError, match="knowledge_from"):
        cs.membership_mask(initial.iloc[:, :3], dates, ["A", "B"])
    with pytest.raises(ValueError, match="Overlapping"):
        cs.membership_mask(history, dates, ["A", "B"], effective_only=True)
    with pytest.raises(ValueError, match="Missing start"):
        cs.membership_mask(initial.assign(effective_from=None), dates, ["A", "B"])
    with pytest.raises(ValueError, match="coverage"):
        cs.membership_mask(initial, dates, ["A"])
    with pytest.raises(ValueError, match="explicit membership"):
        cs.membership_mask(initial.assign(effective_from=20240101), dates, ["A", "B"])
    with pytest.raises(ValueError, match="UTC effective"):
        cs.membership_mask(initial.assign(effective_from="2024-01-01T10:00Z"), dates, ["A", "B"])
    with pytest.raises(ValueError, match="timezone"):
        cs.membership_mask(initial.assign(knowledge_from="2024-01-01"), dates, ["A", "B"])


def test_next_open_factor_outcomes_and_missing_exit():
    dates = pd.date_range("2024-01-01", periods=4, tz="UTC")
    prices = pd.DataFrame(
        [[50, 50, 50], [100, 100, 100], [110, 100, 90], [110, 100, 90]],
        index=dates,
        columns=list("ABC"),
    )
    scores = pd.DataFrame([[1, 2, 3]] * 2, index=dates[[0, 3]], columns=prices.columns)
    report = cs.factor_report(scores, prices, prices, horizons=(1, 2))
    assert report.loc[(dates[0], 1), "spread"] == 0
    assert report.loc[(dates[0], 2), "spread"] == pytest.approx(-0.2)
    assert report.loc[(dates[0], 2), "rank_ic"] == pytest.approx(-1)
    assert pd.isna(report.loc[(dates[3], 1), "spread"])
    assert report.loc[(dates[0], 2), "entry"] == dates[1]
    assert report.loc[(dates[0], 2), "exit"] == dates[2]
    tied = scores.iloc[:1].astype(float)
    tied.iloc[0] = [0.1 + 0.2, 0.3, 0.6]
    sample = cs.factor_report(tied, prices, prices, horizons=(2,)).iloc[0]
    assert sample.rank_ic == pytest.approx(-(3**0.5) / 2)
    assert pd.isna(sample.spread)
    prices.loc[dates[2], "B"] = np.nan
    gap = cs.factor_report(scores, prices, prices, horizons=(2,)).iloc[0]
    assert gap.missing_outcomes == 1 and pd.isna(gap.rank_ic) and pd.isna(gap.spread)
    with pytest.raises(ValueError, match="horizon"):
        cs.factor_report(scores, prices, prices, horizons=(0,))


def test_equal_weight_variable_count_preserves_cash_and_missing_input_errors():
    selected = pd.DataFrame([[True, False], [True, True], [False, False]])
    weights = cs.equal_weight(selected)
    assert weights.values.tolist() == [[1, 0], [0.5, 0.5], [0, 0]]
    assert cs.equal_weight(selected, slots=2).iloc[0].sum() == 0.5
    with pytest.raises(ValueError):
        cs.equal_weight(pd.DataFrame([[True, None]]))
