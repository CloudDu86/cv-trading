"""
Real-Time Inference Pipeline
=============================

End-to-end pipeline: fetch live data → align → render in-memory → predict.

No disk I/O during inference — all images are rendered to numpy arrays
and converted to GPU tensors directly in memory.
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import transforms

from src.data.fetcher import USStockFetcher
from src.data.alignment import TIMEFRAME_DURATIONS, compute_close_times
from src.model.fusion import MultiTimeframeFusionNet
from src.rendering.candle_renderer import CandleRenderer


# Class index → human-readable signal
SIGNAL_MAP = {0: "Short", 1: "Hold", 2: "Long"}

# Fetch periods per timeframe (enough to guarantee 60+ candles)
FETCH_PERIODS = {"1d": "6mo", "4h": "3mo", "1h": "1mo"}

# Fixed timeframe order
TF_ORDER = ["1d", "4h", "1h"]


class InferencePipeline:
    """In-memory inference pipeline for multi-timeframe candlestick classification.

    Parameters
    ----------
    model_path : str or Path
        Path to saved MultiTimeframeFusionNet state_dict (.pt file).
    num_classes : int
        Number of output classes. Default 3.
    device : torch.device or None
        Compute device. Auto-detects GPU if None.
    lookback : int
        Number of candles per timeframe window. Default 60.
    """

    # Hardcoded normalization — computed from our dataset, NOT ImageNet
    MEAN = [0.054188, 0.059333, 0.007995]
    STD = [0.205021, 0.212153, 0.041707]

    def __init__(
        self,
        model_path: str,
        num_classes: int = 3,
        device: torch.device | None = None,
        lookback: int = 60,
    ) -> None:
        # Device
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device

        # Model
        self.model = MultiTimeframeFusionNet(
            num_classes=num_classes,
            dropout_fc1=0.0,   # No dropout at inference
            dropout_fc2=0.0,
        )
        state = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device)
        self.model.eval()

        # Renderer (in-memory, no file output)
        self.renderer = CandleRenderer()

        # Normalization transform
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.MEAN, std=self.STD),
        ])

        self.lookback = lookback

    def _fetch_latest(self, symbol: str) -> dict[str, pd.DataFrame]:
        """Fetch latest OHLCV data for all 3 timeframes."""
        fetcher = USStockFetcher(symbol)
        data = {}
        for tf in TF_ORDER:
            data[tf] = fetcher.fetch(interval=tf, period=FETCH_PERIODS[tf])
        return data

    def _get_anchor_and_windows(
        self, data: dict[str, pd.DataFrame]
    ) -> tuple[pd.Timestamp, dict[str, pd.DataFrame]]:
        """Determine the latest valid anchor and extract lookback windows.

        Anchor = close time of the last 1h candle.
        For each timeframe, take the last `lookback` candles whose
        close_time <= anchor.
        """
        df_1h = data["1h"]
        last_open = df_1h.index[-1]
        anchor_ts = last_open + TIMEFRAME_DURATIONS["1h"]

        windows = {}
        for tf in TF_ORDER:
            df = data[tf]
            close_times = compute_close_times(df.index, tf)
            # Find all candles with close_time <= anchor
            mask = close_times <= anchor_ts
            valid = df[mask]
            if len(valid) < self.lookback:
                raise RuntimeError(
                    f"Not enough {tf} candles: need {self.lookback}, "
                    f"got {len(valid)}. Try fetching a longer period."
                )
            windows[tf] = valid.iloc[-self.lookback:]

        return anchor_ts, windows

    def _render_and_tensorize(
        self, windows: dict[str, pd.DataFrame]
    ) -> dict[str, torch.Tensor]:
        """Render each window to image, convert to normalized GPU tensor."""
        tensors = {}
        for tf in TF_ORDER:
            # Render to numpy (224, 224, 3) uint8
            arr = self.renderer.render(windows[tf])
            # ToTensor + Normalize → [1, 3, 224, 224] on device
            tensor = self.transform(arr).unsqueeze(0).to(self.device)
            tensors[tf] = tensor
        return tensors

    @torch.no_grad()
    def predict(self, symbol: str = "QQQ") -> dict:
        """Run full inference pipeline for a symbol.

        Steps: fetch → align → render in-memory → normalize → forward → softmax.

        Parameters
        ----------
        symbol : str
            Ticker symbol. Default "QQQ".

        Returns
        -------
        dict with keys:
            symbol      : str
            timestamp   : str (ISO format, UTC)
            signal      : str ("Long", "Short", or "Hold")
            confidence  : float (probability of the predicted class)
            probs       : dict {"Short": float, "Hold": float, "Long": float}
        """
        # 1. Fetch latest data
        data = self._fetch_latest(symbol)

        # 2. Align: anchor from last 1h candle, extract windows
        anchor_ts, windows = self._get_anchor_and_windows(data)

        # 3. Render in-memory + tensorize
        tensors = self._render_and_tensorize(windows)

        # 4. Forward pass
        logits = self.model(tensors["1d"], tensors["4h"], tensors["1h"])
        probs = F.softmax(logits, dim=1).squeeze(0)  # [3]

        # 5. Parse result
        pred_idx = probs.argmax().item()
        confidence = probs[pred_idx].item()

        return {
            "symbol": symbol.upper(),
            "timestamp": anchor_ts.isoformat(),
            "signal": SIGNAL_MAP[pred_idx],
            "confidence": confidence,
            "probs": {
                "Short": probs[0].item(),
                "Hold": probs[1].item(),
                "Long": probs[2].item(),
            },
        }
