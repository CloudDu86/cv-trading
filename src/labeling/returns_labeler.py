"""
Forward Return Labeler
======================

Labels each aligned sample based on the forward return of the 1h close price.

For anchor time T:
    1. Find the 1h candle whose close_time == T  (index i in the 1h DataFrame)
    2. Look ahead: C_future = close[i + horizon]
    3. Return R = (C_future - C_current) / C_current
    4. Label:  R > threshold  → 1 (long)
              R < -threshold → -1 (short)
              else           →  0 (hold)

The label uses FUTURE data intentionally (it's what the model learns to predict).
The model's INPUT (images) must never see this future — that's the aligner's job.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.labeling.base import BaseLabeler


class ForwardReturnLabeler(BaseLabeler):
    """Labels based on forward price returns over a specified horizon.

    Parameters
    ----------
    horizon : int
        Number of 1h candles to look ahead. Default 5 (~half a trading day).
    threshold : float
        Minimum absolute return to assign a directional label.
        Default 0.006 (0.6%) — tuned for US large-cap ETFs like QQQ.
    price_col : str
        Column to use for return calculation. Default 'close'.
    """

    def __init__(
        self,
        horizon: int = 5,
        threshold: float = 0.006,
        price_col: str = "close",
    ) -> None:
        self.horizon = horizon
        self.threshold = threshold
        self.price_col = price_col

    def generate_labels(
        self,
        alignment_index: pd.DataFrame,
        hourly_data: pd.DataFrame,
    ) -> pd.DataFrame:
        """Generate labels for each anchor in the alignment index.

        Parameters
        ----------
        alignment_index : pd.DataFrame
            Must contain 'anchor_ts' and 'tf_1h_end_idx' columns.
        hourly_data : pd.DataFrame
            The full 1h OHLCV DataFrame with a DatetimeIndex.

        Returns
        -------
        pd.DataFrame with columns:
            anchor_ts       : pd.Timestamp
            h1_end_idx      : int (original index into 1h data)
            price_current   : float
            price_future    : float
            forward_return  : float
            label           : int (-1, 0, or 1)
        """
        prices = hourly_data[self.price_col].values
        max_idx = len(prices) - 1

        records: list[dict] = []

        for _, row in alignment_index.iterrows():
            anchor_ts = row["anchor_ts"]
            h1_idx = int(row["tf_1h_end_idx"])

            future_idx = h1_idx + self.horizon

            # Skip if future index is out of bounds
            if future_idx > max_idx:
                continue

            c_current = prices[h1_idx]
            c_future = prices[future_idx]

            # Guard against division by zero / bad data
            if c_current <= 0 or np.isnan(c_current) or np.isnan(c_future):
                continue

            fwd_return = (c_future - c_current) / c_current

            if fwd_return > self.threshold:
                label = 1
            elif fwd_return < -self.threshold:
                label = -1
            else:
                label = 0

            records.append({
                "anchor_ts": anchor_ts,
                "h1_end_idx": h1_idx,
                "price_current": c_current,
                "price_future": c_future,
                "forward_return": fwd_return,
                "label": label,
            })

        result = pd.DataFrame(records)
        if len(result) > 0:
            result["anchor_ts"] = pd.to_datetime(result["anchor_ts"], utc=True)
        return result

    def describe(self) -> dict:
        """Return metadata for MLflow logging."""
        return {
            "labeler": "ForwardReturnLabeler",
            "horizon": self.horizon,
            "threshold": self.threshold,
            "price_col": self.price_col,
        }
