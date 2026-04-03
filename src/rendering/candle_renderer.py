"""
K-Line Image Rendering Engine
==============================

Converts OHLCV DataFrames (60-candle windows) into standardized 224x224
candlestick chart images suitable for CNN input.

Style spec:
    - Pure black background
    - Bright green (#00FF00) up candles, bright red (#FF0000) down candles
    - Optional volume bars at bottom (~25% of image height)
    - Optional MA overlay lines (pre-computed, passed as DataFrame columns)
    - NO axes, ticks, labels, gridlines, borders, or legends
    - Thick wicks (candle_linewidth=2.0) to survive 224x224 resize
    - show_nontrading=False: real price gaps preserved (overnight, weekend)

Memory management:
    - Uses matplotlib Agg backend (no GUI)
    - plt.close('all') after every render
    - gc.collect() every GC_INTERVAL renders during batch operations
"""

from __future__ import annotations

import gc
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Must be before any other matplotlib import

import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
from PIL import Image

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

IMAGE_SIZE = (224, 224)
DPI = 100
GC_INTERVAL = 50  # gc.collect() every N renders

# Panel ratio: candlestick area vs volume area (3:1 ≈ 75%/25%)
PANEL_RATIOS = (3, 1)

# mplfinance custom style: pure black, bright red/green
_MARKET_COLORS = mpf.make_marketcolors(
    up="#00FF00",
    down="#FF0000",
    edge="inherit",
    wick="inherit",
    volume="in",  # Volume bars colored same as candles
)

CANDLE_STYLE = mpf.make_mpf_style(
    base_mpf_style="nightclouds",
    marketcolors=_MARKET_COLORS,
    facecolor="black",
    figcolor="black",
    gridstyle="",       # No grid
    y_on_right=False,
)

# Width config: thick wicks to survive resize interpolation
WIDTH_CONFIG = dict(
    candle_linewidth=2.0,   # Wick line thickness (critical for pin bars)
    candle_width=0.6,       # Body width as fraction of spacing
)

# MA overlay colours (bright, high-contrast against black background)
MA_COLORS = {
    20: "#FFD700",   # Gold — short-term trend
    60: "#00BFFF",   # Deep sky blue — long-term trend
}


# ---------------------------------------------------------------------------
# CandleRenderer
# ---------------------------------------------------------------------------

class CandleRenderer:
    """Renders OHLCV DataFrames into standardized candlestick chart images.

    Parameters
    ----------
    image_size : tuple[int, int]
        Output image dimensions (width, height). Default (224, 224).
    dpi : int
        Matplotlib figure DPI. Higher = more detail before resize. Default 100.

    Usage
    -----
    >>> renderer = CandleRenderer()
    >>> img_array = renderer.render(ohlcv_df)       # numpy (224, 224, 3)
    >>> renderer.render_to_file(ohlcv_df, Path("out.png"))
    """

    def __init__(
        self,
        image_size: tuple[int, int] = IMAGE_SIZE,
        dpi: int = DPI,
        volume: bool = True,
        ma_periods: list[int] | None = None,
    ) -> None:
        self.image_size = image_size
        self.dpi = dpi
        self.volume = volume
        self.ma_periods = ma_periods or []

    def _prepare_df(self, ohlcv: "pd.DataFrame") -> "pd.DataFrame":
        """Ensure DataFrame has capitalized columns as required by mplfinance."""
        df = ohlcv.copy()

        # mplfinance expects capitalized column names
        col_map = {
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
        df = df.rename(columns=col_map)

        # Drop rows where all OHLC values are NaN (avoids mplfinance crash)
        ohlc = ["Open", "High", "Low", "Close"]
        df = df.dropna(subset=ohlc, how="all")

        # Ensure DatetimeIndex (mplfinance requirement)
        if not hasattr(df.index, "tz"):
            raise ValueError("DataFrame index must be a timezone-aware DatetimeIndex")

        return df

    def render(self, ohlcv: "pd.DataFrame") -> np.ndarray:
        """Render an OHLCV DataFrame into a numpy array.

        Parameters
        ----------
        ohlcv : pd.DataFrame
            DataFrame with columns [open, high, low, close, volume] and
            a DatetimeIndex. Typically 60 rows (one lookback window).

        Returns
        -------
        np.ndarray
            Shape (H, W, 3), dtype uint8, RGB. Default (224, 224, 3).
        """
        df = self._prepare_df(ohlcv)

        # All-NaN window: return blank black image
        if len(df) == 0:
            return np.zeros((self.image_size[1], self.image_size[0], 3), dtype=np.uint8)

        buf = io.BytesIO()

        try:
            plot_kwargs = dict(
                type="candle",
                style=CANDLE_STYLE,
                volume=self.volume,
                axisoff=True,
                tight_layout=True,
                show_nontrading=False,
                update_width_config=WIDTH_CONFIG,
                savefig=dict(
                    fname=buf,
                    dpi=self.dpi,
                    bbox_inches="tight",
                    pad_inches=0,
                ),
            )
            if self.volume:
                plot_kwargs["panel_ratios"] = PANEL_RATIOS

            # MA overlay lines (pre-computed columns in DataFrame)
            addplots = []
            for period in self.ma_periods:
                col = f"MA{period}"
                if col in df.columns and df[col].notna().any():
                    color = MA_COLORS.get(period, "#FFFFFF")
                    addplots.append(mpf.make_addplot(df[col], color=color, width=1.5))
            if addplots:
                plot_kwargs["addplot"] = addplots

            mpf.plot(df, **plot_kwargs)
        finally:
            plt.close("all")

        buf.seek(0)
        img = Image.open(buf)

        # Convert RGBA -> RGB (black background, alpha not needed)
        if img.mode == "RGBA":
            background = Image.new("RGB", img.size, (0, 0, 0))
            background.paste(img, mask=img.split()[3])
            img = background
        elif img.mode != "RGB":
            img = img.convert("RGB")

        # Resize to target dimensions
        img = img.resize(self.image_size, Image.LANCZOS)

        return np.array(img, dtype=np.uint8)

    def render_to_file(self, ohlcv: "pd.DataFrame", filepath: Path) -> None:
        """Render and save directly to a PNG file.

        Parameters
        ----------
        ohlcv : pd.DataFrame
            OHLCV DataFrame (see render()).
        filepath : Path
            Output file path. Parent directories created automatically.
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        arr = self.render(ohlcv)
        img = Image.fromarray(arr)
        img.save(filepath, format="PNG")

    def render_batch(
        self,
        windows: list["pd.DataFrame"],
        filepaths: list[Path] | None = None,
    ) -> list[np.ndarray]:
        """Render multiple OHLCV windows with memory management.

        Parameters
        ----------
        windows : list of DataFrames
            Each DataFrame is one lookback window.
        filepaths : list of Paths, optional
            If provided, also saves each image to disk.

        Returns
        -------
        list of np.ndarray, each shape (H, W, 3).
        """
        results: list[np.ndarray] = []

        for i, window in enumerate(windows):
            arr = self.render(window)
            results.append(arr)

            if filepaths is not None:
                fp = Path(filepaths[i])
                fp.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr).save(fp, format="PNG")

            # Periodic garbage collection
            if (i + 1) % GC_INTERVAL == 0:
                gc.collect()

        return results
