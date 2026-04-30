# build_signals.py
"""
Build the signals panel from factor_panel, including forward returns
for evaluation (e.g. fwd_ret_1_5 for t+1 -> t+5 window).

Usage:
    (finstage1 env) python build_signals.py
"""

import os

import numpy as np
import pandas as pd


# FACTOR_PANEL_PATH = "data/processed/factor_panel.parquet"
FACTOR_PANEL_PATH = "data/processed/factor_panel_with_fundamentals.parquet"
# SIGNALS_PATH = "data/processed/signals.parquet"
SIGNALS_PATH = "data/processed/signals_fund.parquet"


def compute_fwd_ret_1_5(df: pd.DataFrame, ret_col: str = "ret") -> pd.DataFrame:
    """
    Compute forward 5-day cumulative return for each stock:

        fwd_ret_1_5(t) = (1 + ret_{t+1}) * ... * (1 + ret_{t+5}) - 1

    Notes:
        - Computed separately per stock_id.
        - Last few days of each stock's history will be NaN because
          we don't have full 5-day lookahead.
        - This column is meant ONLY for evaluation, not as agent input.
    """
    if ret_col not in df.columns:
        raise ValueError(f"Column '{ret_col}' not found in factor panel.")

    df = df.sort_values(["stock_id", "date"]).copy()

    # Group by stock so that we don't leak across names
    grouped = df.groupby("stock_id", group_keys=False)

    # Shift future returns: ret_{t+1}..ret_{t+5}
    for h in range(1, 6):
        df[f"_fwd_step_{h}"] = grouped[ret_col].shift(-h)

    step_cols = [f"_fwd_step_{h}" for h in range(1, 6)]

    # Only compute if we have all 5 future days available
    valid_mask = df[step_cols].notna().all(axis=1)

    # (1 + r1) * ... * (1 + r5) - 1
    tmp_prod = (1.0 + df[step_cols]).prod(axis=1) - 1.0
    df["fwd_ret_1_5"] = np.where(valid_mask, tmp_prod, np.nan)

    # Drop temp columns
    df = df.drop(columns=step_cols)

    return df


def main() -> None:
    if not os.path.exists(FACTOR_PANEL_PATH):
        raise FileNotFoundError(f"Factor panel not found at {FACTOR_PANEL_PATH}")

    print(f"[build_signals] Loading factor panel from {FACTOR_PANEL_PATH} ...")
    df = pd.read_parquet(FACTOR_PANEL_PATH)

    print("[build_signals] Computing fwd_ret_1_5 (t+1 -> t+5) ...")
    df = compute_fwd_ret_1_5(df, ret_col="ret")

    # For now, signals = factor_panel + fwd_ret_1_5
    os.makedirs(os.path.dirname(SIGNALS_PATH), exist_ok=True)
    df.to_parquet(SIGNALS_PATH, index=False)
    print(f"[build_signals] Saved signals panel to {SIGNALS_PATH}")

    # Quick sanity check print
    print("\n[build_signals] Sanity check:")
    print("columns:", df.columns.tolist())
    print(df[["date", "stock_id", "ret", "fwd_ret_1_5"]].head(10))


if __name__ == "__main__":
    main()
