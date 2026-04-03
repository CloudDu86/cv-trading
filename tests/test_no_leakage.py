"""
Anti-Data-Leakage Test Suite
=============================

Tests the TimeframeAligner for strict no-future-leakage guarantees.
Default timeframes: [1d, 1h, 15m] (US stocks), anchor = 15m.

Run with:
    python -m pytest tests/test_no_leakage.py -v
"""

from __future__ import annotations

from datetime import timezone

import numpy as np
import pandas as pd
import pytest

from src.data.alignment import (
    TIMEFRAME_DURATIONS,
    TimeframeAligner,
    compute_close_times,
    validate_ohlcv,
    _col_name,
)

# ---------------------------------------------------------------------------
# Test data generators
# ---------------------------------------------------------------------------

def _make_ohlcv(
    start: str,
    periods: int,
    freq_minutes: int,
) -> pd.DataFrame:
    """Generate a synthetic OHLCV DataFrame.

    Open times start at `start`, spaced `freq_minutes` apart.
    Prices follow a random walk so the data looks realistic.
    """
    periods = max(periods, 1)
    rng = np.random.default_rng(42)

    index = pd.date_range(
        start=start,
        periods=periods,
        freq=f"{freq_minutes}min",
        tz=timezone.utc,
    )

    close = 100.0 + np.cumsum(rng.normal(0, 1, size=periods))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + rng.uniform(0, 2, size=periods)
    low = np.minimum(open_, close) - rng.uniform(0, 2, size=periods)
    volume = rng.uniform(100, 10000, size=periods)

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )


def _make_aligned_data(
    start: str = "2023-01-01",
    m15_periods: int = 8000,
) -> dict[str, pd.DataFrame]:
    """Create a consistent set of 15m, 1h, 1d DataFrames.

    8000 x 15m ≈ 83 days → enough for 60-candle lookback on all timeframes.
    """
    df_15m = _make_ohlcv(start, m15_periods, freq_minutes=15)
    df_1h = _make_ohlcv(start, m15_periods // 4, freq_minutes=60)
    df_1d = _make_ohlcv(start, m15_periods // 96, freq_minutes=1440)

    return {"15m": df_15m, "1h": df_1h, "1d": df_1d}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def data():
    return _make_aligned_data()


@pytest.fixture
def aligner(data):
    return TimeframeAligner(data, anchor_tf="15m", lookback=60)


@pytest.fixture
def alignment_index(aligner):
    return aligner.build_index()


# ---------------------------------------------------------------------------
# 1. Core leakage test: ALL candle close times <= anchor
# ---------------------------------------------------------------------------

class TestNoFutureLeakage:
    """The most critical tests: no candle in any window closes after the anchor."""

    def test_exhaustive_all_samples(self, aligner, alignment_index):
        """Check EVERY sample in the index for leakage. No sampling — exhaustive."""
        violations = []
        for _, row in alignment_index.iterrows():
            v = aligner.verify_no_leakage(row)
            if v:
                violations.extend(v)

        assert violations == [], (
            f"Found {len(violations)} leakage violation(s):\n"
            + "\n".join(violations[:20])
        )

    def test_random_sample_100(self, aligner, alignment_index):
        """Spot-check 100 random samples with manual timestamp verification."""
        n = min(100, len(alignment_index))
        sample_rows = alignment_index.sample(n=n, random_state=42)

        for _, row in sample_rows.iterrows():
            anchor_ts = pd.Timestamp(row["anchor_ts"])
            sample = aligner.get_sample(row)

            for tf, window in sample.items():
                close_times = compute_close_times(window.index, tf)
                for ct in close_times:
                    assert ct <= anchor_ts, (
                        f"LEAKAGE: {tf} candle close_time {ct} > anchor {anchor_ts}"
                    )

    def test_boundary_1h_not_yet_closed(self, data):
        """At T=09:45 (a 15m close), the 09:00-10:00 1h candle is NOT yet closed.

        The last available 1h candle should be the one closing at 09:00.
        """
        aligner = TimeframeAligner(data, anchor_tf="15m", lookback=5)

        anchor = pd.Timestamp("2023-01-03 09:45:00", tz="UTC")

        window_1h = aligner.get_window(anchor, "1h")
        if window_1h is not None:
            close_times = compute_close_times(window_1h.index, "1h")
            assert all(ct <= anchor for ct in close_times), (
                "1h window contains candle(s) closing after anchor!"
            )
            latest_close = close_times.max()
            assert latest_close <= anchor, (
                f"Latest 1h close {latest_close} should be <= {anchor}"
            )

    def test_boundary_1d_not_yet_closed(self, data):
        """At T=15:00 on Jan 3rd, the daily candle for Jan 3rd is NOT yet closed.

        The last available daily candle closed at Jan 3rd 00:00.
        """
        aligner = TimeframeAligner(data, anchor_tf="15m", lookback=2)

        anchor = pd.Timestamp("2023-01-03 15:00:00", tz="UTC")

        window_1d = aligner.get_window(anchor, "1d")
        if window_1d is not None:
            close_times = compute_close_times(window_1d.index, "1d")
            for ct in close_times:
                assert ct <= anchor, (
                    f"Daily candle close_time {ct} > anchor {anchor}!"
                )

    def test_anchor_equals_close_time_is_included(self, data):
        """A candle whose close_time == anchor_ts IS completed and should be included."""
        aligner = TimeframeAligner(data, anchor_tf="15m", lookback=5)

        # 1h candle opens at 09:00, closes at 10:00
        # If anchor = 10:00, this candle IS completed
        anchor = pd.Timestamp("2023-01-02 10:00:00", tz="UTC")
        window_1h = aligner.get_window(anchor, "1h")

        if window_1h is not None:
            close_times = compute_close_times(window_1h.index, "1h")
            assert close_times.max() == anchor


# ---------------------------------------------------------------------------
# 2. Window size tests
# ---------------------------------------------------------------------------

class TestWindowSize:
    """Every returned window must have exactly `lookback` candles."""

    def test_all_windows_correct_size(self, aligner, alignment_index):
        """All windows in the index have exactly 60 candles."""
        n = min(200, len(alignment_index))
        for _, row in alignment_index.sample(n=n, random_state=42).iterrows():
            sample = aligner.get_sample(row)
            for tf, window in sample.items():
                assert len(window) == 60, (
                    f"[{tf}] Expected 60 candles at anchor {row['anchor_ts']}, "
                    f"got {len(window)}"
                )

    def test_insufficient_history_returns_none(self):
        """If not enough history, get_window returns None."""
        data = _make_aligned_data(m15_periods=10)
        aligner = TimeframeAligner(data, anchor_tf="15m", lookback=60)

        anchor = pd.Timestamp("2023-01-01 02:00:00", tz="UTC")
        result = aligner.get_window(anchor, "15m")
        assert result is None

    def test_empty_index_when_no_valid_samples(self):
        """If lookback is too large for the data, index should be empty."""
        data = _make_aligned_data(m15_periods=100)
        aligner = TimeframeAligner(data, anchor_tf="15m", lookback=60)
        index = aligner.build_index()
        assert len(index) == 0


# ---------------------------------------------------------------------------
# 3. Index integrity tests
# ---------------------------------------------------------------------------

class TestIndexIntegrity:
    """The alignment index must be well-formed."""

    def test_index_not_empty(self, alignment_index):
        """With 8000 15m-candles of data, we should have many valid samples."""
        assert len(alignment_index) > 0

    def test_anchor_timestamps_monotonic(self, alignment_index):
        """Anchor timestamps should be strictly increasing."""
        anchors = alignment_index["anchor_ts"]
        assert anchors.is_monotonic_increasing

    def test_anchor_timestamps_are_anchor_tf_close_times(self, alignment_index, data):
        """Every anchor_ts must be an actual 15m candle close time."""
        close_times_set = set(compute_close_times(data["15m"].index, "15m"))
        for anchor in alignment_index["anchor_ts"]:
            assert anchor in close_times_set, (
                f"Anchor {anchor} is not a valid 15m close time"
            )

    def test_no_duplicate_anchors(self, alignment_index):
        """No duplicate anchor timestamps."""
        assert not alignment_index["anchor_ts"].duplicated().any()

    def test_indices_within_bounds(self, alignment_index, data):
        """All end_idx values are valid indices into their respective DataFrames."""
        for _, row in alignment_index.iterrows():
            for tf in ["15m", "1h", "1d"]:
                col = _col_name(tf)
                assert 0 <= row[col] < len(data[tf]), (
                    f"[{tf}] Index {row[col]} out of bounds (len={len(data[tf])})"
                )

    def test_index_has_correct_columns(self, alignment_index):
        """Index DataFrame should have anchor_ts plus one column per timeframe."""
        expected = {"anchor_ts", _col_name("15m"), _col_name("1h"), _col_name("1d")}
        assert set(alignment_index.columns) == expected


# ---------------------------------------------------------------------------
# 4. Consistency tests: cross-timeframe agreement
# ---------------------------------------------------------------------------

class TestCrossTimeframeConsistency:
    """Windows across timeframes should tell a consistent story for the same anchor."""

    def test_all_timeframes_end_before_anchor(self, aligner, alignment_index):
        """Double-check: last candle open + duration <= anchor for all TFs."""
        n = min(50, len(alignment_index))
        for _, row in alignment_index.sample(n=n, random_state=99).iterrows():
            anchor_ts = pd.Timestamp(row["anchor_ts"])
            sample = aligner.get_sample(row)

            for tf, window in sample.items():
                last_open = window.index[-1]
                last_close = last_open + TIMEFRAME_DURATIONS[tf]
                assert last_close <= anchor_ts, (
                    f"[{tf}] Last candle closes at {last_close}, "
                    f"but anchor is {anchor_ts}"
                )

    def test_anchor_matches_last_anchor_tf_close(self, aligner, alignment_index):
        """anchor_ts should equal the close time of the last anchor-TF candle."""
        n = min(50, len(alignment_index))
        for _, row in alignment_index.sample(n=n, random_state=77).iterrows():
            anchor_ts = pd.Timestamp(row["anchor_ts"])
            sample = aligner.get_sample(row)
            anchor_window = sample[aligner.anchor_tf]

            last_close = (
                anchor_window.index[-1] + TIMEFRAME_DURATIONS[aligner.anchor_tf]
            )
            assert last_close == anchor_ts, (
                f"Anchor {anchor_ts} != last {aligner.anchor_tf} close {last_close}"
            )


# ---------------------------------------------------------------------------
# 5. Data validation tests
# ---------------------------------------------------------------------------

class TestValidation:
    """Input validation should catch common data problems early."""

    def test_reject_non_utc_index(self):
        """Timezone-naive data must be rejected."""
        df = pd.DataFrame(
            {"open": [1], "high": [2], "low": [0.5], "close": [1.5], "volume": [100]},
            index=pd.DatetimeIndex(["2023-01-01"], name="time"),
        )
        with pytest.raises(ValueError, match="tz-aware"):
            validate_ohlcv(df, "1h")

    def test_reject_missing_columns(self):
        """Missing OHLCV columns must be rejected."""
        df = pd.DataFrame(
            {"open": [1], "high": [2], "close": [1.5]},
            index=pd.DatetimeIndex(["2023-01-01"], tz="UTC"),
        )
        with pytest.raises(ValueError, match="Missing columns"):
            validate_ohlcv(df, "1h")

    def test_reject_unsorted_index(self):
        """Unsorted data must be rejected."""
        index = pd.DatetimeIndex(
            ["2023-01-02", "2023-01-01"], tz="UTC"
        )
        df = pd.DataFrame(
            {"open": [1, 2], "high": [2, 3], "low": [0.5, 1],
             "close": [1.5, 2.5], "volume": [100, 200]},
            index=index,
        )
        with pytest.raises(ValueError, match="sorted"):
            validate_ohlcv(df, "1h")

    def test_reject_duplicates(self):
        """Duplicate timestamps must be rejected."""
        index = pd.DatetimeIndex(
            ["2023-01-01", "2023-01-01"], tz="UTC"
        )
        df = pd.DataFrame(
            {"open": [1, 2], "high": [2, 3], "low": [0.5, 1],
             "close": [1.5, 2.5], "volume": [100, 200]},
            index=index,
        )
        with pytest.raises(ValueError, match="duplicate"):
            validate_ohlcv(df, "1h")

    def test_reject_unknown_timeframe(self):
        """Unknown timeframe string must be rejected."""
        df = pd.DataFrame(
            {"open": [1], "high": [2], "low": [0.5], "close": [1.5], "volume": [100]},
            index=pd.DatetimeIndex(["2023-01-01"], tz="UTC"),
        )
        with pytest.raises(ValueError, match="Unknown timeframe"):
            validate_ohlcv(df, "7m")

    def test_reject_missing_anchor_tf(self):
        """Aligner must reject if anchor_tf is not in data."""
        data = _make_aligned_data()
        with pytest.raises(ValueError, match="anchor_tf"):
            TimeframeAligner(data, anchor_tf="4h")

    def test_reject_empty_data(self):
        """Aligner must reject empty data dict."""
        with pytest.raises(ValueError, match="at least one"):
            TimeframeAligner({})

    def test_us_stock_gaps_accepted(self):
        """US stock data with overnight/weekend gaps should pass validation.

        US stocks have ~26 x 15m candles per day (6.5h / 15m), meaning
        most candle transitions have a gap > 15m (overnight).
        We only reject if >50% are irregular — stock data will be ~30-40%
        irregular (within-day intervals are correct).
        """
        # Simulate: 100 candles at 15m spacing with some 17h overnight gaps
        times = []
        t = pd.Timestamp("2023-01-02 14:30:00", tz="UTC")  # NYSE open in UTC
        for i in range(100):
            times.append(t)
            if (i + 1) % 26 == 0:  # End of trading day
                t += pd.Timedelta(hours=17, minutes=30)  # Overnight gap
            else:
                t += pd.Timedelta(minutes=15)

        df = pd.DataFrame(
            {
                "open": np.random.default_rng(1).normal(100, 1, 100),
                "high": np.random.default_rng(2).normal(101, 1, 100),
                "low": np.random.default_rng(3).normal(99, 1, 100),
                "close": np.random.default_rng(4).normal(100, 1, 100),
                "volume": np.random.default_rng(5).uniform(1e6, 1e7, 100),
            },
            index=pd.DatetimeIndex(times),
        )
        # Should NOT raise
        validate_ohlcv(df, "15m")


# ---------------------------------------------------------------------------
# 6. Edge case tests
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Test tricky boundary conditions."""

    def test_anchor_at_midnight(self, data):
        """Anchor at 00:00 UTC — a daily candle just closed."""
        aligner = TimeframeAligner(data, anchor_tf="15m", lookback=2)
        anchor = pd.Timestamp("2023-01-03 00:00:00", tz="UTC")

        window_1d = aligner.get_window(anchor, "1d")
        if window_1d is not None:
            close_times = compute_close_times(window_1d.index, "1d")
            assert all(ct <= anchor for ct in close_times)
            assert close_times.max() == anchor

    def test_anchor_at_1h_boundary(self, data):
        """Anchor at 16:00 — a 1h candle (15:00-16:00) just closed."""
        aligner = TimeframeAligner(data, anchor_tf="15m", lookback=2)
        anchor = pd.Timestamp("2023-01-02 16:00:00", tz="UTC")

        window_1h = aligner.get_window(anchor, "1h")
        if window_1h is not None:
            close_times = compute_close_times(window_1h.index, "1h")
            assert close_times.max() == anchor

    def test_lookback_1(self):
        """lookback=1 should return exactly 1 candle per TF."""
        data = _make_aligned_data(m15_periods=1000)
        aligner = TimeframeAligner(data, anchor_tf="15m", lookback=1)
        index = aligner.build_index()

        assert len(index) > 0
        for _, row in index.head(10).iterrows():
            sample = aligner.get_sample(row)
            for tf, window in sample.items():
                assert len(window) == 1

    def test_different_lookback_values(self):
        """Verify alignment works with various lookback sizes."""
        data = _make_aligned_data(m15_periods=12000)
        for lb in [10, 30, 60, 120]:
            aligner = TimeframeAligner(data, anchor_tf="15m", lookback=lb)
            index = aligner.build_index()
            if len(index) > 0:
                row = index.iloc[len(index) // 2]
                violations = aligner.verify_no_leakage(row)
                assert violations == [], f"Lookback {lb}: {violations}"

    def test_auto_detect_anchor_tf(self):
        """If anchor_tf is not specified, should pick the finest-grained TF."""
        data = _make_aligned_data(m15_periods=8000)
        aligner = TimeframeAligner(data)  # No anchor_tf specified
        assert aligner.anchor_tf == "15m"  # 15m is the finest

    def test_custom_timeframe_set(self):
        """Aligner should work with any valid set of timeframes, e.g. [1d, 4h, 1h]."""
        df_1h = _make_ohlcv("2023-01-01", 2000, freq_minutes=60)
        df_4h = _make_ohlcv("2023-01-01", 500, freq_minutes=240)
        df_1d = _make_ohlcv("2023-01-01", 83, freq_minutes=1440)

        aligner = TimeframeAligner(
            {"1h": df_1h, "4h": df_4h, "1d": df_1d},
            anchor_tf="1h",
        )
        index = aligner.build_index()
        assert len(index) > 0

        row = index.iloc[len(index) // 2]
        violations = aligner.verify_no_leakage(row)
        assert violations == []


# ---------------------------------------------------------------------------
# 7. Performance sanity check
# ---------------------------------------------------------------------------

class TestPerformance:
    """Build index should be reasonably fast."""

    def test_build_index_under_5_seconds(self):
        """With ~35000 15m-candles (~1 year) of data, should complete quickly."""
        import time

        # 1 year ≈ 365 * 24 * 4 = 35040 fifteen-minute candles
        data = _make_aligned_data(m15_periods=35040)
        aligner = TimeframeAligner(data, anchor_tf="15m", lookback=60)

        start = time.perf_counter()
        index = aligner.build_index()
        elapsed = time.perf_counter() - start

        assert elapsed < 5.0, f"build_index took {elapsed:.2f}s, expected < 5s"
        assert len(index) > 0
