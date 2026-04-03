"""
US Stock Data Fetcher
=====================

Fetches OHLCV data from Yahoo Finance using the yfinance library.
All timestamps are normalized to UTC to ensure cross-timeframe alignment.

Key yfinance constraints:
    - Daily ('1d'): up to 'max' history (decades)
    - Intraday ('1h', '15m'): max 730 calendar days of history
    - Intraday data is returned in exchange-local timezone (US/Eastern)
      and MUST be converted to UTC before use
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf


class USStockFetcher:
    """Fetches and normalizes OHLCV data for US stocks via yfinance.

    Parameters
    ----------
    symbol : str
        Ticker symbol, e.g. 'QQQ', 'AAPL', 'SPY'.

    Usage
    -----
    >>> fetcher = USStockFetcher("QQQ")
    >>> df = fetcher.fetch("1h", period="730d")
    >>> fetcher.save_to_parquet(df, Path("data/raw/QQQ/1h.parquet"))
    """

    # yfinance interval strings that map to our timeframe convention
    VALID_INTERVALS = {"1d", "1h", "15m", "30m", "5m"}

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol.upper()
        self.ticker = yf.Ticker(self.symbol)

    def fetch(
        self,
        interval: str,
        period: str = "730d",
    ) -> pd.DataFrame:
        """Fetch OHLCV data from Yahoo Finance.

        Parameters
        ----------
        interval : str
            Candle interval: '1d', '1h', '15m', etc.
        period : str
            Lookback period: '730d', 'max', '1y', etc.
            For intraday intervals, yfinance caps at ~730 days.

        Returns
        -------
        pd.DataFrame
            Columns: [open, high, low, close, volume] (all lowercase).
            Index: pd.DatetimeIndex with tz=UTC (candle open times).
            Sorted ascending by time, no duplicates.
        """
        if interval not in self.VALID_INTERVALS:
            raise ValueError(
                f"Invalid interval '{interval}'. "
                f"Supported: {self.VALID_INTERVALS}"
            )

        df = self.ticker.history(
            period=period,
            interval=interval,
            auto_adjust=True,   # Adjusted OHLC (splits/dividends handled)
            prepost=False,      # Regular trading hours only
        )

        if df.empty:
            raise RuntimeError(
                f"yfinance returned no data for {self.symbol} "
                f"interval={interval} period={period}. "
                f"Check if the ticker is valid and the period is supported."
            )

        # --- Normalize ---

        # 1. Lowercase column names (yfinance returns 'Open', 'High', etc.)
        df.columns = df.columns.str.lower()

        # 2. Keep only OHLCV columns (yfinance may include 'dividends', 'stock splits')
        df = df[["open", "high", "low", "close", "volume"]].copy()

        # 3. Convert timezone to UTC
        #    - Daily data: yfinance returns tz-naive or exchange-tz timestamps
        #    - Intraday data: yfinance returns US/Eastern (or exchange-local) tz
        if df.index.tz is None:
            # Daily data often comes tz-naive; localize as UTC
            # (Yahoo daily candles represent the full trading day, keyed by date)
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")

        # 4. Remove any duplicate timestamps (rare but possible with yfinance)
        df = df[~df.index.duplicated(keep="first")]

        # 5. Sort ascending (should already be, but enforce)
        df = df.sort_index()

        # 6. Drop rows with NaN OHLC (can happen at edges)
        df = df.dropna(subset=["open", "high", "low", "close"])

        return df

    @staticmethod
    def save_to_parquet(df: pd.DataFrame, filepath: Path) -> None:
        """Save DataFrame to parquet, creating parent directories if needed.

        Parameters
        ----------
        df : pd.DataFrame
            OHLCV DataFrame with DatetimeIndex.
        filepath : Path
            Output path, e.g. Path("data/raw/QQQ/1h.parquet").
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(filepath, engine="pyarrow")

    @staticmethod
    def load_from_parquet(filepath: Path) -> pd.DataFrame:
        """Load a previously saved parquet file.

        Ensures the index is a proper UTC DatetimeIndex.
        """
        filepath = Path(filepath)
        df = pd.read_parquet(filepath, engine="pyarrow")

        # Ensure UTC timezone on loaded data
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        elif str(df.index.tz) != "UTC":
            df.index = df.index.tz_convert("UTC")

        return df
