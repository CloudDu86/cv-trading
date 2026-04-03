"""
Chronological Train / Val / Test Splitter
==========================================

Splits labeled samples by time order with mandatory gaps between segments
to prevent look-ahead bias from overlapping lookback windows.

Gap = 60 trading days (compatible with the longest lookback: 60 daily candles).
"""

from __future__ import annotations

import pandas as pd


class ChronologicalSplitter:
    """Splits time-ordered data into train / val / test with enforced gaps.

    Parameters
    ----------
    train_ratio, val_ratio, test_ratio : float
        Proportions (must sum to 1.0 before gap removal).
    gap_rows : int
        Number of rows to discard between each segment.
        Default 60 — matches 60 daily candles (~60 trading days).
    """

    def __init__(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        gap_rows: int = 60,
    ) -> None:
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.gap_rows = gap_rows

    def split(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split a time-sorted DataFrame into (train, val, test).

        The DataFrame must already be sorted by time (anchor_ts ascending).
        Gaps of `gap_rows` are discarded between train/val and val/test.

        Returns
        -------
        (train_df, val_df, test_df) — disjoint subsets, no overlap.
        """
        n = len(df)
        gap = self.gap_rows

        # Usable rows after removing 2 gaps
        usable = n - 2 * gap
        if usable <= 0:
            raise ValueError(
                f"Not enough data ({n} rows) for 2 gaps of {gap}. "
                f"Need at least {2 * gap + 3} rows."
            )

        n_train = int(usable * self.train_ratio)
        n_val = int(usable * self.val_ratio)
        # test gets the remainder
        n_test = usable - n_train - n_val

        # Boundaries
        train_end = n_train
        gap1_end = train_end + gap
        val_end = gap1_end + n_val
        gap2_end = val_end + gap
        # test_end = gap2_end + n_test (== n)

        train_df = df.iloc[:train_end].reset_index(drop=True)
        val_df = df.iloc[gap1_end:val_end].reset_index(drop=True)
        test_df = df.iloc[gap2_end:gap2_end + n_test].reset_index(drop=True)

        return train_df, val_df, test_df
