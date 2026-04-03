"""
Multi-Timeframe Alignment Module
================================

Aligns arbitrary timeframes of OHLCV data with strict no-future-leakage guarantees.
Timeframes are fully configurable — the module is not hardcoded to any specific set.

Core invariant:
    For any anchor timestamp T (the close time of a completed anchor-timeframe candle),
    ALL candles returned in any timeframe window satisfy: candle_close_time <= T.

A "completed candle" means:
    candle_close_time = candle_open_time + candle_duration
    For 15m: open 09:30 → close 09:45, available at T >= 09:45
    For 1h:  open 13:00 → close 14:00, available at T >= 14:00
    For 1d:  open 00:00 → close 00:00 next day, available at T >= 00:00 next day

Note on US stocks:
    Market hours are ~6.5h/day with gaps (overnight, weekends, holidays).
    The aligner does NOT assume uniform candle spacing — it works purely on
    completed candle close times via binary search.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TIMEFRAME_DURATIONS: dict[str, timedelta] = {
    "15m": timedelta(minutes=15),
    "30m": timedelta(minutes=30),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
}


def _col_name(timeframe: str) -> str:
    """Convert timeframe string to a safe column name for the index DataFrame.

    '15m' -> 'tf_15m_end_idx', '1d' -> 'tf_1d_end_idx'
    """
    return f"tf_{timeframe}_end_idx"


# ---------------------------------------------------------------------------
# Data validation
# ---------------------------------------------------------------------------

def validate_ohlcv(df: pd.DataFrame, timeframe: str) -> None:
    """Validate that an OHLCV DataFrame meets our requirements.

    For US stocks, irregular intervals (overnight gaps, weekends) are expected.
    We only reject data with >50% irregular intervals (indicates wrong timeframe).
    """
    if timeframe not in TIMEFRAME_DURATIONS:
        raise ValueError(
            f"Unknown timeframe '{timeframe}'. "
            f"Supported: {list(TIMEFRAME_DURATIONS.keys())}"
        )

    # Accept both lowercase and capitalized column names
    col_lower = {c.lower() for c in df.columns}
    required_cols = {"open", "high", "low", "close", "volume"}
    missing = required_cols - col_lower
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(
            "DataFrame index must be a DatetimeIndex (candle open times, UTC)."
        )

    if df.index.tz is None:
        raise ValueError(
            "DatetimeIndex must be tz-aware (UTC). "
            "Use df.index = df.index.tz_localize('UTC')."
        )

    if not df.index.is_monotonic_increasing:
        raise ValueError("Index must be sorted in ascending order.")

    # Note: validate_ohlcv no longer rejects duplicates — callers must
    # deduplicate beforehand (see TimeframeAligner.__init__).

    # For US stocks, gaps are normal (overnight, weekends, holidays).
    # Only reject if the MAJORITY of intervals are wrong — that indicates
    # the timeframe label itself is incorrect (e.g. passing 1d data as 15m).
    if len(df) >= 2:
        expected = TIMEFRAME_DURATIONS[timeframe]
        diffs = df.index.to_series().diff().dropna()
        bad = diffs[diffs != expected]
        if len(bad) > 0:
            pct_bad = len(bad) / len(diffs) * 100
            if pct_bad > 50:
                raise ValueError(
                    f"{timeframe} data has {pct_bad:.1f}% irregular intervals. "
                    f"Expected {expected}. This likely means the timeframe label "
                    f"is incorrect. First bad gap at {bad.index[0]}: {bad.iloc[0]}"
                )


def compute_close_times(
    open_times: pd.DatetimeIndex, timeframe: str
) -> pd.DatetimeIndex:
    """Compute the close time for each candle given its open time.

    close_time = open_time + duration
    """
    duration = TIMEFRAME_DURATIONS[timeframe]
    return open_times + duration


# ---------------------------------------------------------------------------
# TimeframeAligner
# ---------------------------------------------------------------------------

class TimeframeAligner:
    """Aligns multi-timeframe data with strict no-future-leakage guarantee.

    Parameters
    ----------
    data : dict mapping timeframe string to OHLCV DataFrame.
        Each DataFrame is indexed by candle *open* time (pd.DatetimeIndex, UTC).
        Must contain columns: open, high, low, close, volume.

    anchor_tf : str
        The finest-grained timeframe used as the anchor. Alignment index is
        built from the close times of this timeframe's candles.

    lookback : int
        Number of completed candles required per timeframe per sample.
        Default 60.

    Usage
    -----
    >>> aligner = TimeframeAligner(
    ...     {"1d": df_d, "1h": df_1h, "15m": df_15m},
    ...     anchor_tf="15m",
    ... )
    >>> index = aligner.build_index()
    >>> window = aligner.get_window(some_timestamp, "1h")
    """

    def __init__(
        self,
        data: dict[str, pd.DataFrame],
        anchor_tf: str | None = None,
        lookback: int = 60,
    ) -> None:
        if len(data) == 0:
            raise ValueError("data must contain at least one timeframe.")

        # Determine anchor: use the provided value, or pick the finest-grained TF
        if anchor_tf is not None:
            if anchor_tf not in data:
                raise ValueError(
                    f"anchor_tf '{anchor_tf}' not found in data keys: {list(data.keys())}"
                )
        else:
            # Auto-detect: pick the timeframe with the smallest duration
            anchor_tf = min(data.keys(), key=lambda tf: TIMEFRAME_DURATIONS[tf])

        self.anchor_tf = anchor_tf
        self.timeframes = sorted(
            data.keys(), key=lambda tf: TIMEFRAME_DURATIONS[tf]
        )

        # Deduplicate and validate each timeframe
        for tf in self.timeframes:
            if tf not in TIMEFRAME_DURATIONS:
                raise ValueError(f"Unknown timeframe: {tf}")
            df = data[tf]
            n_dups = df.index.duplicated().sum()
            if n_dups > 0:
                print(f"  [DEDUP] {tf}: dropped {n_dups} duplicate timestamps")
                data[tf] = df[~df.index.duplicated(keep="last")]
            validate_ohlcv(data[tf], tf)

        self.data = data
        self.lookback = lookback

        # Pre-compute close times for each timeframe (vectorised, fast).
        self.close_times: dict[str, np.ndarray] = {}
        for tf, df in self.data.items():
            self.close_times[tf] = compute_close_times(df.index, tf).values

    # ------------------------------------------------------------------
    # Core: find the last completed candle at or before anchor time T
    # ------------------------------------------------------------------

    def _last_completed_idx(self, timeframe: str, anchor_ts: pd.Timestamp) -> int:
        """Return the integer index of the last candle whose close_time <= anchor_ts.

        Returns -1 if no candle satisfies the constraint.

        Uses np.searchsorted for O(log n) performance.
        """
        ct = self.close_times[timeframe]
        anchor_i64 = np.datetime64(anchor_ts.asm8)
        idx = int(np.searchsorted(ct, anchor_i64, side="right")) - 1
        return idx

    # ------------------------------------------------------------------
    # Public: get a lookback window
    # ------------------------------------------------------------------

    def get_window(
        self,
        anchor_ts: pd.Timestamp,
        timeframe: str,
    ) -> pd.DataFrame | None:
        """Return the most recent `self.lookback` completed candles for *timeframe*
        as of anchor time *anchor_ts*.

        Returns None if fewer than `lookback` candles are available.

        Guarantees
        ----------
        Every returned row satisfies: candle_close_time <= anchor_ts.
        """
        end_idx = self._last_completed_idx(timeframe, anchor_ts)
        start_idx = end_idx - self.lookback + 1

        if start_idx < 0:
            return None  # Not enough history

        return self.data[timeframe].iloc[start_idx : end_idx + 1]

    # ------------------------------------------------------------------
    # Public: build full alignment index
    # ------------------------------------------------------------------

    def build_index(self) -> pd.DataFrame:
        """Build the alignment index over all valid anchor timestamps.

        For each completed anchor-TF candle close time T, we check that all
        timeframes have at least `lookback` completed candles available.
        Only timestamps satisfying this for ALL timeframes are included.

        Returns
        -------
        pd.DataFrame with columns:
            anchor_ts           : pd.Timestamp
            tf_{tf}_end_idx     : int (one column per timeframe)
        """
        anchor_close = self.close_times[self.anchor_tf]
        other_tfs = [tf for tf in self.timeframes if tf != self.anchor_tf]

        rows: list[dict] = []

        for i, anchor_i64 in enumerate(anchor_close):
            anchor_ts = pd.Timestamp(anchor_i64)

            # Anchor TF: the current candle IS the anchor, so end_idx == i
            anchor_end = i
            if anchor_end - self.lookback + 1 < 0:
                continue

            row = {
                "anchor_ts": anchor_ts,
                _col_name(self.anchor_tf): anchor_end,
            }

            # Other timeframes: binary search for last completed candle
            skip = False
            for tf in other_tfs:
                end = self._last_completed_idx(tf, anchor_ts)
                if end - self.lookback + 1 < 0:
                    skip = True
                    break
                row[_col_name(tf)] = end

            if skip:
                continue

            rows.append(row)

        index_df = pd.DataFrame(rows)
        if len(index_df) > 0:
            index_df["anchor_ts"] = pd.to_datetime(index_df["anchor_ts"], utc=True)
        return index_df

    # ------------------------------------------------------------------
    # Public: retrieve all windows for a given alignment row
    # ------------------------------------------------------------------

    def get_sample(self, row: pd.Series) -> dict[str, pd.DataFrame]:
        """Given an alignment index row, return all lookback windows.

        Parameters
        ----------
        row : a row from the DataFrame returned by build_index().

        Returns
        -------
        dict with one key per timeframe, each mapping to a DataFrame
        of exactly `lookback` rows.
        """
        result: dict[str, pd.DataFrame] = {}

        for tf in self.timeframes:
            col = _col_name(tf)
            end_idx = int(row[col])
            start_idx = end_idx - self.lookback + 1
            result[tf] = self.data[tf].iloc[start_idx : end_idx + 1]

        return result

    # ------------------------------------------------------------------
    # Diagnostic: verify no leakage for a sample
    # ------------------------------------------------------------------

    def verify_no_leakage(self, row: pd.Series) -> list[str]:
        """Check a single alignment row for future data leakage.

        Returns a list of violation descriptions. Empty list = clean.
        """
        violations: list[str] = []
        anchor_ts = pd.Timestamp(row["anchor_ts"])

        sample = self.get_sample(row)

        for tf, window in sample.items():
            close_times = compute_close_times(window.index, tf)
            future_candles = close_times[close_times > anchor_ts]
            if len(future_candles) > 0:
                violations.append(
                    f"[{tf}] {len(future_candles)} candle(s) have close_time > anchor "
                    f"{anchor_ts}. First offender: open={future_candles.index[0]}, "
                    f"close={future_candles[0]}"
                )

            if len(window) != self.lookback:
                violations.append(
                    f"[{tf}] Expected {self.lookback} candles, got {len(window)}"
                )

        return violations
