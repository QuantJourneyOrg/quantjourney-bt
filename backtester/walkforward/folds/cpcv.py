# QuantJourney Backtester
# Copyright (c) 2026 QuantJourney.
# Licensed under the Apache License 2.0.
"""Combinatorial evaluation on explicit indices, separate from chronological folds."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CPCVSplit:
    train: pd.DatetimeIndex
    test: pd.DatetimeIndex
    groups: tuple[int, ...]


@dataclass(frozen=True)
class CPCVFoldScheme:
    groups: int = 6
    test_groups: int = 2
    purge: int = 5
    embargo: int = 5

    def __post_init__(self) -> None:
        if any(
            type(x) is not int for x in (self.groups, self.test_groups, self.purge, self.embargo)
        ):
            raise ValueError("Use integer counts")
        if not 0 < self.test_groups < self.groups or min(self.purge, self.embargo) < 0:
            raise ValueError("Invalid group counts or negative gap")

    def generate_folds(
        self, dates: pd.DatetimeIndex, *, label_end: pd.Series | None = None
    ) -> Iterator[CPCVSplit]:
        """Exclude intersecting label intervals and embargo dates after each test block."""
        if (
            not isinstance(dates, pd.DatetimeIndex)
            or dates.hasnans
            or not dates.is_unique
            or not dates.is_monotonic_increasing
            or len(dates) < self.groups
        ):
            raise ValueError("Expected ordered unique dates and nonempty blocks")
        ends = dates
        if label_end is not None:
            if not label_end.index.equals(dates) or label_end.isna().any():
                raise ValueError("Label ends must align with dates")
            ends = pd.DatetimeIndex(label_end)
            if (ends < dates).any():
                raise ValueError("A label cannot end before its observation")
        blocks = np.array_split(np.arange(len(dates)), self.groups)
        for group_ids in combinations(range(self.groups), self.test_groups):
            keep = np.ones(len(dates), dtype=bool)
            for i in group_ids:
                start, stop = int(blocks[i][0]), int(blocks[i][-1]) + 1
                end = ends[blocks[i]].max()
                keep[(dates <= end) & (ends >= dates[start])] = False
                keep[max(0, start - self.purge) : stop + self.embargo] = False
            if not keep.any():
                raise ValueError("No training dates after exclusions")
            yield CPCVSplit(
                dates[keep], dates[np.concatenate([blocks[i] for i in group_ids])], group_ids
            )

    def evaluate(
        self,
        dates: pd.DatetimeIndex,
        fit_predict: Callable[[pd.DatetimeIndex, pd.DatetimeIndex], pd.Series],
        *,
        label_end: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Call a fresh fit per split. Assign each tested block occurrence to one path."""
        paths = comb(self.groups - 1, self.test_groups - 1)
        result = np.full((len(dates), paths), np.nan)
        used = np.zeros(self.groups, dtype=int)
        blocks = np.array_split(np.arange(len(dates)), self.groups)
        for split in self.generate_folds(dates, label_end=label_end):
            values = fit_predict(split.train.copy(deep=True), split.test.copy(deep=True))
            if (
                not isinstance(values, pd.Series)
                or not values.index.equals(split.test)
                or not np.isfinite(values.to_numpy(dtype=float)).all()
            ):
                raise ValueError("Expected finite returns on exactly the test dates")
            for i in split.groups:
                result[blocks[i], used[i]] = values.loc[dates[blocks[i]]].to_numpy(dtype=float)
                used[i] += 1
        if not np.all(used == paths) or not np.isfinite(result).all():
            raise ValueError("Incomplete path reconstruction")
        return pd.DataFrame(result, index=dates, columns=[f"path_{i + 1}" for i in range(paths)])

    def select(
        self, returns: pd.DataFrame, *, annual_rate: float, periods_per_year: int = 252
    ) -> pd.DataFrame:
        """Reselect a fixed return series by daily excess Sharpe. Average tied winners."""
        if (
            type(periods_per_year) is not int
            or periods_per_year <= 0
            or returns.empty
            or not returns.columns.is_unique
            or not np.isfinite(annual_rate)
            or not np.isfinite(returns.to_numpy(dtype=float)).all()
        ):
            raise ValueError("Expected distinct columns and complete, finite returns")

        def select_split(train: pd.DatetimeIndex, test: pd.DatetimeIndex) -> pd.Series:
            sample = returns.loc[train]
            vol = sample.std().where(sample.max() > sample.min())
            scores = ((sample.mean() - annual_rate / periods_per_year) / vol).round(12)
            if not np.isfinite(scores).all():
                raise ValueError("Undefined training Sharpe")
            return returns.loc[test, scores.eq(scores.max())].mean(axis=1)

        if not isinstance(returns.index, pd.DatetimeIndex):
            raise ValueError("Expected trading dates")
        return self.evaluate(returns.index, select_split)
