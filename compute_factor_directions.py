import json
import pandas as pd

from src.data.factor_direction import (
    detect_factor_directions,
)

FACTOR_LIST = [
    "MOM_60_5",
    "MOM_20_5",
    "REV_5",
    "LowVol_60",
    "Beta_STAR50_60",
    "LIQ_Amihud_20",
    "LIQ_Turnover_20",
    "Value_PB",
    "Value_PS",
    "Value_PE",
    "Value_PCF",
]


def add_forward_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute forward returns for each stock:

        fwd_ret_1: close[t+1] / close[t] - 1
        fwd_ret_5: close[t+5] / close[t] - 1

    Returns a DataFrame with ['date', 'stock_id', 'fwd_ret_1', 'fwd_ret_5'].
    """
    prices = prices.sort_values(["stock_id", "date"])
    group = prices.groupby("stock_id", group_keys=False)

    prices["fwd_close_1"] = group["close"].shift(-1)
    prices["fwd_close_5"] = group["close"].shift(-5)

    prices["fwd_ret_1"] = prices["fwd_close_1"] / prices["close"] - 1.0
    prices["fwd_ret_5"] = prices["fwd_close_5"] / prices["close"] - 1.0

    return prices[["date", "stock_id", "fwd_ret_1", "fwd_ret_5"]]


if __name__ == "__main__":
    print("Loading factor panel...")
    # Use factor_panel because it contains the raw factor columns
    factor_panel = pd.read_parquet("data/processed/factor_panel.parquet")

    # Basic sanity check
    missing_factors = [f for f in FACTOR_LIST if f not in factor_panel.columns]
    if missing_factors:
        raise ValueError(f"The following factors are missing in factor_panel: {missing_factors}")

    print("Computing forward returns (fwd_ret_5)...")
    prices = factor_panel[["date", "stock_id", "close"]]
    fwd = add_forward_returns(prices)

    # Merge forward returns into factor panel
    df = factor_panel.merge(fwd, on=["date", "stock_id"], how="left")

    if "fwd_ret_5" not in df.columns:
        raise ValueError("fwd_ret_5 still missing after merge, please check data.")

    print("Detecting factor directions using fwd_ret_5...")
    direction_map = detect_factor_directions(df, FACTOR_LIST, horizon_col="fwd_ret_5")

    print("\n=== Final Direction Map ===")
    print(direction_map)

    outpath = "src/configs/factor_direction_map.json"
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(direction_map, f, indent=2, ensure_ascii=False)
    print(f"\nDirection map saved to {outpath}")
