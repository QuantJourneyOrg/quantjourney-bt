# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.

"""Cross-sectional transformations. Rows are decision dates, columns are securities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _check(first: pd.DataFrame, *others: pd.DataFrame) -> None:
    if first.empty or first.index.has_duplicates or first.columns.has_duplicates:
        raise ValueError("Require a nonempty grid with unique dates and securities")
    for frame in others:
        if not first.index.equals(frame.index) or not first.columns.equals(frame.columns):
            raise ValueError("Factor grids must match exactly")
    for frame in (first, *others):
        if np.isinf(frame.to_numpy(dtype=float, na_value=np.nan)).any():
            raise ValueError("Infinite factor value")


def rank(values: pd.DataFrame, *, higher_is_better: bool = True) -> pd.DataFrame:
    """Assign the best observation 1. Average tied ranks and preserve gaps."""
    _check(values)
    return values.rank(axis=1, pct=True, ascending=higher_is_better, method="average")


def winsorize(values: pd.DataFrame, tail: float = 0.01) -> pd.DataFrame:
    """Clip both tails independently on each date."""
    _check(values)
    if not 0 <= tail < 0.5:
        raise ValueError("tail must be in [0, 0.5)")
    return values.clip(values.quantile(tail, axis=1), values.quantile(1 - tail, axis=1), axis=0)


def zscore(values: pd.DataFrame) -> pd.DataFrame:
    """Use population dispersion. A constant cross-section has no score."""
    _check(values)
    sd = values.std(axis=1, ddof=0)
    return values.sub(values.mean(axis=1), axis=0).div(sd.where(sd.gt(0)), axis=0)


def combine(*factors: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight mean. Each component must be available."""
    if not factors:
        raise ValueError("Provide at least one factor")
    _check(*factors)
    result = factors[0].copy()
    for factor in factors[1:]:
        result = result + factor
    return result / len(factors)


def _order_scores(scores: pd.DataFrame) -> pd.DataFrame:
    # Ignore rounding noise from sums of fractional ranks. Significant digits
    # preserve differences in small scores. Keep unrounded scores for the audit.
    order: pd.DataFrame = scores.apply(
        lambda col: (
            col.map(lambda v: float(format(v, ".14g")), na_action="ignore")
            if pd.api.types.is_float_dtype(col)
            else col
        )
    )
    return order


def _select(scores: pd.DataFrame, n: int, ascending: bool) -> pd.DataFrame:
    _check(scores)
    if type(n) is not int or n < 1:
        raise ValueError("n must be a positive integer")
    order = _order_scores(scores)
    ranks = order.sort_index(axis=1).rank(axis=1, method="first", ascending=ascending)
    return ranks.le(n).fillna(False).reindex(columns=scores.columns)


def top_n(scores: pd.DataFrame, n: int) -> pd.DataFrame:
    return _select(scores, n, False)


def bottom_n(scores: pd.DataFrame, n: int) -> pd.DataFrame:
    return _select(scores, n, True)


def equal_weight(selected: pd.DataFrame, *, slots: int | None = None) -> pd.DataFrame:
    """Split among selections or fixed slots. An empty selection holds cash."""
    _check(selected)
    if not selected.isin([0, 1]).all().all():
        raise ValueError("Expected binary membership")
    if slots is None:
        return selected.astype(float).div(selected.sum(axis=1).clip(lower=1), axis=0)
    if type(slots) is not int or slots < 1:
        raise ValueError("Expected binary membership and a positive slot count")
    if selected.sum(axis=1).gt(slots).any():
        raise ValueError("More selections than slots")
    return selected.astype(float) / slots


def sector_neutralize(values: pd.DataFrame, sectors: pd.DataFrame) -> pd.DataFrame:
    """Subtract each historical sector mean. Unknown classifications stay missing."""
    _check(values)
    if not values.index.equals(sectors.index) or not values.columns.equals(sectors.columns):
        raise ValueError("Sector grid must match the factor")
    result: pd.DataFrame = values.apply(
        lambda row: row - row.groupby(sectors.loc[row.name]).transform("mean"), axis=1
    )
    return result


def rank_ic(scores: pd.DataFrame, forward_returns: pd.DataFrame) -> pd.Series[float]:
    """Spearman correlation on complete pairs. Only for evaluation after trading."""
    _check(scores, forward_returns)
    complete = scores.notna() & forward_returns.notna()
    left = rank(scores.where(complete))
    right = rank(forward_returns.where(complete))
    return left.corrwith(right, axis=1).rename("rank_ic")


def quantile_returns(scores: pd.DataFrame, forward_returns: pd.DataFrame, n: int) -> pd.DataFrame:
    """Gross equal-weight returns. Never reassign a missing outcome to another group."""
    _check(scores, forward_returns)
    if type(n) is not int or n < 2:
        raise ValueError("Require at least two groups")
    groups = (rank(scores) * n).apply(np.ceil)
    result = {}
    for i in range(1, n + 1):
        members = groups.eq(i)
        complete = ~(members & forward_returns.isna()).any(axis=1)
        result[i] = forward_returns.where(members).mean(axis=1).where(complete)
    return pd.DataFrame(result)


def membership_mask(
    history: pd.DataFrame,
    dates: pd.DatetimeIndex,
    assets: list[str],
    *,
    effective_only: bool = False,
) -> pd.DataFrame:
    """Replay membership just before UTC cutoffs. Effective-only history is a diagnostic."""
    cols = ["asset_id", "effective_from", "effective_to"]
    if not effective_only:
        cols.extend(["knowledge_from", "knowledge_to"])
    if history.empty or not history.columns.is_unique or not set(cols).issubset(history):
        raise ValueError(f"Membership requires {cols}")
    if not dates.is_unique or not dates.is_monotonic_increasing or dates.empty or dates.hasnans:
        raise ValueError("Require increasing unique session dates")
    if dates.tz is None or str(dates.tz) != "UTC" or not dates.equals(dates.normalize()):
        raise ValueError("Use midnight UTC session labels")
    if not assets or len(set(assets)) != len(assets):
        raise ValueError("Require unique asset identifiers")
    if not history.asset_id.map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError("Require nonempty asset identifiers")
    if set(history.asset_id) != set(assets):
        raise ValueError("Membership and price identifiers differ. Reconcile coverage first.")
    data = history[cols].copy()
    for col in cols[1:]:
        raw = data[col]
        if any(pd.api.types.is_number(x) for x in raw.dropna()):
            raise ValueError(f"Use explicit membership dates in {col}")
        if col.startswith("knowledge") and any(pd.Timestamp(x).tz is None for x in raw.dropna()):
            raise ValueError("Require timezone-aware knowledge timestamps")
        data[col] = pd.to_datetime(raw, format="mixed", utc=True)
        if col.startswith("effective") and not data[col].equals(data[col].dt.normalize()):
            raise ValueError("Require midnight UTC effective dates")
        if (raw.notna() & data[col].isna()).any():
            raise ValueError(f"Invalid membership timestamp in {col}")
    for prefix in ("effective",) if effective_only else ("effective", "knowledge"):
        start, end = data[prefix + "_from"], data[prefix + "_to"]
        if start.isna().any() or (end.notna() & (end <= start)).any():
            raise ValueError(f"Missing start or invalid {prefix} interval")
    result = pd.DataFrame(False, index=dates, columns=assets)
    for row in data.to_dict(orient="records"):
        asset = str(row["asset_id"])
        active = dates >= pd.Timestamp(row["effective_from"])
        if pd.notna(row["effective_to"]):
            active &= dates < pd.Timestamp(row["effective_to"])
        if not effective_only:
            active &= dates > pd.Timestamp(row["knowledge_from"])
            if pd.notna(row["knowledge_to"]):
                active &= dates <= pd.Timestamp(row["knowledge_to"])
        if result.loc[active, asset].any():
            raise ValueError(f"Overlapping membership for {asset}")
        result.loc[active, asset] = True
    return result


def factor_report(
    scores: pd.DataFrame,
    opens: pd.DataFrame,
    closes: pd.DataFrame,
    *,
    horizons: tuple[int, ...],
    groups: int = 3,
) -> pd.DataFrame:
    """Outcome-only diagnostics. Hold from next open to the close of session h."""
    _check(scores)
    _check(opens, closes)
    if type(groups) is not int or groups < 2:
        raise ValueError("Require at least two groups")
    if (
        not horizons
        or any(type(h) is not int or h < 1 for h in horizons)
        or len(set(horizons)) != len(horizons)
    ):
        raise ValueError("Require distinct positive session horizons")
    if not opens.columns.equals(scores.columns) or not scores.index.isin(opens.index).all():
        raise ValueError("Require scores on matching price sessions and assets")
    for frame in (scores, opens):
        if (
            not isinstance(frame.index, pd.DatetimeIndex)
            or not frame.index.is_monotonic_increasing
            or frame.index.hasnans
        ):
            raise ValueError("Require chronological session dates")
    if (opens <= 0).any().any() or (closes <= 0).any().any():
        raise ValueError("Observed prices must be positive")
    dates = scores.index
    order = _order_scores(scores)
    entry = opens.shift(-1).loc[dates]
    results = []
    for h in horizons:
        outcome = closes.shift(-h).loc[dates].div(entry).sub(1)
        # A missing exit can signal a delisting. Do not rank only surviving names.
        missing = (scores.notna() & outcome.isna()).sum(axis=1)
        eligible_count = scores.count(axis=1)
        complete = (missing == 0) & eligible_count.ge(groups)
        usable = order.where(complete, axis=0)
        by_group = quantile_returns(usable, outcome, groups)
        ic = rank_ic(usable, outcome)
        table = by_group.add_prefix("group_")
        table["spread"] = by_group[groups] - by_group[1]
        table["rank_ic"] = ic
        table["eligible"] = eligible_count
        table["missing_outcomes"] = missing
        table["entry"] = opens.index.to_series().shift(-1).loc[dates]
        table["exit"] = opens.index.to_series().shift(-h).loc[dates]
        table["horizon"] = h
        results.append(table.rename_axis("date"))
    return pd.concat(results).set_index("horizon", append=True).sort_index()
