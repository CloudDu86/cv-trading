"""
Script 05: Real-Time Inference — Trading Signal Dashboard
==========================================================

Runs the full inference pipeline on live market data and prints
a clear trading signal dashboard to the terminal.

Usage:
    python scripts/05_run_inference.py              # Default: QQQ
    python scripts/05_run_inference.py --symbol SPY  # Custom symbol
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.pipeline import InferencePipeline


# Signal → display config
SIGNAL_STYLE = {
    "Long":  {"icon": ">>>", "label": "LONG  (Buy)"},
    "Short": {"icon": "<<<", "label": "SHORT (Sell)"},
    "Hold":  {"icon": "---", "label": "HOLD  (Wait)"},
}


def print_dashboard(result: dict, elapsed: float) -> None:
    """Print a clear, formatted trading signal dashboard."""
    sig = result["signal"]
    style = SIGNAL_STYLE[sig]
    probs = result["probs"]

    w = 60  # dashboard width

    print()
    print("=" * w)
    print(f"{'AI TRADING SIGNAL DASHBOARD':^{w}}")
    print("=" * w)
    print()

    # Symbol & timestamp
    print(f"  Symbol        :  {result['symbol']}")
    print(f"  Anchor Time   :  {result['timestamp']}")
    print(f"  Inference     :  {elapsed:.2f}s")
    print()

    # Probability breakdown
    print("-" * w)
    print(f"{'PROBABILITY BREAKDOWN':^{w}}")
    print("-" * w)

    bar_width = 30
    for label, prob in probs.items():
        filled = int(prob * bar_width)
        bar = "#" * filled + "." * (bar_width - filled)
        marker = " <--" if label == sig else ""
        print(f"  {label:>5s}  [{bar}]  {prob:6.2%}{marker}")

    print()

    # Final signal
    print("=" * w)
    print(f"  {style['icon']}  SIGNAL:  {style['label']}  (confidence: {result['confidence']:.1%})")
    print("=" * w)
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real-time trading signal inference")
    parser.add_argument("--symbol", type=str, default="QQQ",
                        help="Ticker symbol (default: QQQ)")
    args = parser.parse_args()

    # --- Device diagnostics ---
    print(f"PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        device = torch.device("cuda")
    else:
        print("GPU: Not available, using CPU")
        device = torch.device("cpu")

    # --- Locate model weights ---
    model_path = PROJECT_ROOT / "outputs" / "models" / "fusion_mtf_best.pt"
    if not model_path.exists():
        print(f"ERROR: Model weights not found at {model_path}")
        print("       Run scripts/04_train.py first to train the model.")
        sys.exit(1)
    print(f"Model: {model_path}")

    # --- Initialize pipeline ---
    print(f"\nInitializing inference pipeline...")
    pipeline = InferencePipeline(
        model_path=str(model_path),
        device=device,
    )
    print("Pipeline ready.\n")

    # --- Run inference ---
    print(f"Fetching live data for {args.symbol.upper()}...")
    t0 = time.time()
    result = pipeline.predict(args.symbol)
    elapsed = time.time() - t0

    # --- Display ---
    print_dashboard(result, elapsed)


if __name__ == "__main__":
    main()
