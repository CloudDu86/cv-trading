"""Abstract base class for labeling strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseLabeler(ABC):
    """Interface for all labeling strategies."""

    @abstractmethod
    def generate_labels(
        self,
        alignment_index: pd.DataFrame,
        hourly_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Generate labels for each anchor timestamp.

        Parameters
        ----------
        alignment_index : pd.DataFrame
            Output of TimeframeAligner.build_index().
        hourly_data : pd.DataFrame
            The 1h OHLCV DataFrame (used to compute forward returns).

        Returns
        -------
        pd.DataFrame with columns: ['anchor_ts', 'label', 'forward_return']
        """

    @abstractmethod
    def describe(self) -> dict:
        """Return metadata about this labeling scheme (for MLflow logging)."""
