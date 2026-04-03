"""
Script 06: Simple Vectorised Backtest
======================================

Reads prediction CSV from 05_dump_predictions.py and simulates trading
with configurable confidence threshold and per-asset fees.

Each prediction is treated as an independent bet (no position tracking).
Trading rules:
  - Long  when prob_up   > threshold AND prob_up is max
  - Short when prob_down  > threshold AND prob_down is max
  - Hold  otherwise

Usage:
    python scripts/06_backtest.py \
        --predictions outputs/predictions/pred_20260403_015023.csv

    python scripts/06_backtest.py \
        --predictions outputs/predictions/pred_20260403_015023.csv \
        --conf_threshold 0.55
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Round-trip fee rates by asset class
DEFAULT_FEES = {
    "BTCUSD": 0.002,
    "ETHUSD": 0.002,
    "EURUSD": 0.0002,
    "GBPUSD": 0.0002,
    "GBPJPY": 0.0002,
    "USDJPY": 0.0002,
    "NAS100": 0.0004,
    "US30":   0.0004,
    "XAUUSD": 0.0004,
    "USOIL":  0.0004,
}


def generate_signals(df: pd.DataFrame, threshold: float) -> pd.Series:
    """Generate trade signals: +1 (long), -1 (short), 0 (hold).

    A signal fires only when the probability exceeds the threshold AND
    is the highest of the three classes (prevents ambiguous overlap at
    low thresholds).
    """
    conditions = [
        (df["prob_up"] > threshold)
        & (df["prob_up"] > df["prob_down"])
        & (df["prob_up"] > df["prob_neutral"]),

        (df["prob_down"] > threshold)
        & (df["prob_down"] > df["prob_up"])
        & (df["prob_down"] > df["prob_neutral"]),
    ]
    return pd.Series(np.select(conditions, [1, -1], default=0), index=df.index)


def compute_pnl(df: pd.DataFrame, fees: dict[str, float]) -> pd.DataFrame:
    """Add gross_pnl, fee, net_pnl columns to the DataFrame."""
    df = df.copy()
    df["gross_pnl"] = df["signal"] * df["forward_return"]
    df["fee"] = df["signal"].abs() * df["symbol"].map(fees).fillna(0.0004)
    df["net_pnl"] = df["gross_pnl"] - df["fee"]
    return df


def summarise(df: pd.DataFrame, threshold: float, label: str = "") -> dict:
    """Compute summary statistics for trades (signal != 0)."""
    trades = df[df["signal"] != 0]
    n_trades = len(trades)

    if n_trades == 0:
        return {
            "label": label, "threshold": threshold,
            "n_trades": 0, "n_long": 0, "n_short": 0,
            "win_rate": 0, "avg_gross": 0, "avg_net": 0,
            "cum_net_pnl": 0, "expectancy": 0, "profit_factor": 0,
        }

    n_long = (trades["signal"] == 1).sum()
    n_short = (trades["signal"] == -1).sum()
    wins = trades["net_pnl"] > 0
    win_rate = wins.sum() / n_trades

    gross_profit = trades.loc[trades["gross_pnl"] > 0, "gross_pnl"].sum()
    gross_loss = trades.loc[trades["gross_pnl"] < 0, "gross_pnl"].sum()
    profit_factor = gross_profit / abs(gross_loss) if gross_loss != 0 else float("inf")

    return {
        "label": label,
        "threshold": threshold,
        "n_trades": n_trades,
        "n_long": int(n_long),
        "n_short": int(n_short),
        "win_rate": round(win_rate, 4),
        "avg_gross": round(trades["gross_pnl"].mean(), 6),
        "avg_net": round(trades["net_pnl"].mean(), 6),
        "cum_net_pnl": round(trades["net_pnl"].sum(), 4),
        "expectancy": round(trades["net_pnl"].mean(), 6),
        "profit_factor": round(profit_factor, 3),
    }


def print_summary(s: dict) -> None:
    """Pretty-print a summary dict."""
    label = s["label"] or "ALL"
    print(f"  {label:12s}  trades={s['n_trades']:>6,}  "
          f"L/S={s['n_long']:,}/{s['n_short']:,}  "
          f"win={s['win_rate']:.1%}  "
          f"E[gross]={s['avg_gross']:+.5f}  "
          f"E[net]={s['avg_net']:+.5f}  "
          f"cum_net={s['cum_net_pnl']:+.4f}  "
          f"PF={s['profit_factor']:.2f}")


def run_backtest(df: pd.DataFrame, threshold: float, fees: dict[str, float]) -> None:
    """Run full backtest at a given threshold and print results."""
    df = df.copy()
    df["signal"] = generate_signals(df, threshold)
    df = compute_pnl(df, fees)

    print(f"\n{'='*80}")
    print(f"  BACKTEST  |  Confidence threshold = {threshold:.2f}")
    print(f"{'='*80}")

    # Overall
    overall = summarise(df, threshold, "OVERALL")
    print_summary(overall)

    # Per-symbol
    print(f"\n  Per-Symbol Breakdown:")
    print(f"  {'-'*74}")
    symbols = sorted(df["symbol"].unique())
    symbol_results = []
    for sym in symbols:
        s = summarise(df[df["symbol"] == sym], threshold, sym)
        symbol_results.append(s)
        if s["n_trades"] > 0:
            print_summary(s)

    # Long vs Short breakdown
    longs = df[df["signal"] == 1]
    shorts = df[df["signal"] == -1]
    if len(longs) > 0:
        long_win = (longs["net_pnl"] > 0).sum() / len(longs)
        long_avg = longs["net_pnl"].mean()
        print(f"\n  Long  trades: {len(longs):,}  win={long_win:.1%}  E[net]={long_avg:+.5f}")
    if len(shorts) > 0:
        short_win = (shorts["net_pnl"] > 0).sum() / len(shorts)
        short_avg = shorts["net_pnl"].mean()
        print(f"  Short trades: {len(shorts):,}  win={short_win:.1%}  E[net]={short_avg:+.5f}")

    print(f"{'='*80}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simple vectorised backtest on model predictions")
    parser.add_argument("--predictions", type=str, required=True,
                        help="Path to prediction CSV from 05_dump_predictions.py")
    parser.add_argument("--conf_threshold", type=float, default=None,
                        help="Single threshold to test (default: scan multiple)")
    args = parser.parse_args()

    # --- Load predictions ---
    pred_path = Path(args.predictions)
    if not pred_path.is_absolute():
        pred_path = Path(__file__).resolve().parent.parent / pred_path
    if not pred_path.exists():
        print(f"ERROR: Prediction file not found: {pred_path}")
        sys.exit(1)

    df = pd.read_csv(pred_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    print(f"Loaded {len(df):,} predictions from {pred_path.name}")
    print(f"Symbols: {sorted(df['symbol'].unique())}")
    print(f"Date range: {df['timestamp'].min()} → {df['timestamp'].max()}")

    fees = DEFAULT_FEES

    if args.conf_threshold is not None:
        # Single threshold mode
        run_backtest(df, args.conf_threshold, fees)
    else:
        # Scan multiple thresholds
        thresholds = [0.40, 0.45, 0.50, 0.55, 0.60]
        print(f"\n{'='*80}")
        print(f"  THRESHOLD SCAN")
        print(f"{'='*80}")
        print(f"  {'Thresh':>6s}  {'Trades':>7s}  {'L/S':>11s}  "
              f"{'Win%':>6s}  {'E[net]':>10s}  {'Cum Net':>10s}  {'PF':>6s}")
        print(f"  {'-'*68}")

        for t in thresholds:
            tmp = df.copy()
            tmp["signal"] = generate_signals(tmp, t)
            tmp = compute_pnl(tmp, fees)
            s = summarise(tmp, t)
            print(f"  {t:6.2f}  {s['n_trades']:>7,}  "
                  f"{s['n_long']:>5,}/{s['n_short']:<5,}  "
                  f"{s['win_rate']:>5.1%}  "
                  f"{s['avg_net']:>+10.6f}  "
                  f"{s['cum_net_pnl']:>+10.4f}  "
                  f"{s['profit_factor']:>6.2f}")

        print(f"{'='*80}")

        # Also run detailed report at best threshold
        print("\n  Detailed report at threshold 0.50:")
        run_backtest(df, 0.50, fees)


if __name__ == "__main__":
    main()
