"""
Risk Model ABC and Chain
========================

Every risk model implements ``adjust(weights, returns) → weights``.
``RiskModelChain`` composes multiple models sequentially.

Copyright (c) 2026 QuantJourney.
Licensed under the Apache License 2.0.
"""

from __future__ import annotations

import abc
from collections.abc import Iterator
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from .position_limit import PositionLimitModel


def _aligned_returns(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    if (
        not weights.index.is_unique
        or not weights.index.is_monotonic_increasing
        or not weights.index.equals(returns.index)
        or not weights.columns.is_unique
        or not returns.columns.is_unique
        or not weights.columns.isin(returns.columns).all()
    ):
        raise ValueError("Risk returns must align with unique ordered weight dates and instruments")
    return returns.loc[:, weights.columns]


class RiskModel(abc.ABC):
    """
    Abstract risk-adjustment layer.

    Receives raw target weights and historical asset returns,
    returns adjusted weights.  Stateless between calls to ``adjust``
    (state like rolling vol is computed on the fly from the provided
    returns window).
    """

    @abc.abstractmethod
    def adjust(
        self,
        weights: pd.DataFrame,
        returns: pd.DataFrame,
        *,
        metadata: dict | None = None,
    ) -> pd.DataFrame:
        """
        Adjust *weights* given historical *returns*.

        Parameters
        ----------
        weights : DataFrame
            Target weights, shape (n_dates, n_instruments).  May sum
            to > 1 (leveraged) or < 1 (partial investment).
        returns : DataFrame
            Daily asset returns, same shape / columns as *weights*.
        metadata : dict, optional
            Extra context (e.g. sector map, factor exposures).

        Returns
        -------
        DataFrame
            Adjusted weights, same shape as input.
        """
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def __repr__(self) -> str:
        return f"{self.name}()"


class RiskModelChain(RiskModel):
    """
    Compose multiple risk models sequentially.

    The output of model *i* is fed as input to model *i+1*.

    Example::

        chain = RiskModelChain([
            VolTargetModel(target_vol=0.15),
            PositionLimitModel(max_weight=0.40),
        ])
        adjusted = chain.adjust(weights, returns)
    """

    def __init__(self, models: list[RiskModel]):
        if not models:
            raise ValueError("RiskModelChain requires at least one model")
        self._models = list(models)

    def adjust(
        self,
        weights: pd.DataFrame,
        returns: pd.DataFrame,
        *,
        metadata: dict | None = None,
    ) -> pd.DataFrame:
        w = weights
        for model in self._models:
            w = model.adjust(w, returns, metadata=metadata)
        # Later scaling can undo an earlier constraint. Final passes only reduce exposure.
        limits = list(self._limits())
        for limit in limits:
            w = limit._reduce_to_caps(w, metadata)
        if limits:
            floor = max(limit.min_weight for limit in limits)
            if floor:
                w = w.mask(w.abs() < floor, 0.0)
        return w

    def _limits(self) -> Iterator[PositionLimitModel]:
        from .position_limit import PositionLimitModel

        for model in self._models:
            if isinstance(model, PositionLimitModel):
                yield model
            elif isinstance(model, RiskModelChain):
                yield from model._limits()

    @property
    def name(self) -> str:
        names = ", ".join(m.name for m in self._models)
        return f"Chain({names})"

    def __repr__(self) -> str:
        return self.name

    def __len__(self) -> int:
        return len(self._models)

    def __iter__(self):
        return iter(self._models)
