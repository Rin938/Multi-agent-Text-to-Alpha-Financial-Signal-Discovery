import os
import json
from typing import Optional

import numpy as np
import pandas as pd


DEFAULT_PANEL_PATH = "data/processed/panel.parquet"
DEFAULT_INDEX_PANEL_PATH = "data/processed/index_panel.parquet"
DEFAULT_FACTOR_UNIVERSE_PATH = "src/configs/factor_universe_v2.json"
DEFAULT_OUT_PATH = "data/processed/factor_panel.parquet"


def load_factor_universe(path: str = DEFAULT_FACTOR_UNIVERSE_PATH):
    """
    Load factor universe definition from JSON.
    Currently this function is not strictly required for the calculations,
    but it is useful to keep the factor list in one place and for validation.
    """
    with open(path, "r", encoding="utf-8") as f:
        factors = json.load(f)
    return factors


def load_panels(
    panel_path: str = DEFAULT_PANEL_PATH,
    index_panel_path: str = DEFAULT_INDEX_PANEL_PATH,
):
    """
    Load stock panel and index panel from parquet files.
    """
    stock_panel = pd.read_parquet(panel_path)
    index_panel = pd.read_parquet(index_panel_path)
    return stock_panel, index_panel


def add_daily_returns(stock_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily log returns for each stock and add a 'ret' column.

    ret_t = ln(close_t / close_{t-1})
    """
    stock_panel = stock_panel.sort_values(["stock_id", "date"])
    stock_panel["ret"] = (
        stock_panel.groupby("stock_id")["close"]
        .apply(lambda s: np.log(s / s.shift(1)))
        .reset_index(level=0, drop=True)
    )
    return stock_panel


def get_star50_returns(index_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Extract STAR50 index series and compute its daily log returns.

    Returns a DataFrame with columns: ['date', 'ret_m'].
    """
    star50 = index_panel[index_panel["index_name"] == "STAR50"].copy()
    star50 = star50.sort_values("date")
    star50["ret_m"] = np.log(star50["close"] / star50["close"].shift(1))
    star50 = star50[["date", "ret_m"]]
    return star50


def compute_momentum_and_reversal(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute MOM_60_5, MOM_20_5 and REV_5 using close prices.

    MOM_60_5: ln(close[t-5] / close[t-60])
    MOM_20_5: ln(close[t-5] / close[t-20])
    REV_5:    -ln(close[t] / close[t-5])
    """
    df = df.sort_values(["stock_id", "date"])

    group = df.groupby("stock_id")

    # lagged closes
    close_t = group["close"].transform(lambda s: s)
    close_t_minus_5 = group["close"].transform(lambda s: s.shift(5))
    close_t_minus_20 = group["close"].transform(lambda s: s.shift(20))
    close_t_minus_60 = group["close"].transform(lambda s: s.shift(60))

    # momentum
    df["MOM_60_5"] = np.log(close_t_minus_5 / close_t_minus_60)
    df["MOM_20_5"] = np.log(close_t_minus_5 / close_t_minus_20)

    # reversal
    df["REV_5"] = -np.log(close_t / close_t_minus_5)

    return df


def compute_lowvol(df: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """
    Compute LowVol_60: negative of 60-day rolling std of daily returns.

    LowVol_60 = -std(ret_{t-window+1 : t})
    """
    df = df.sort_values(["stock_id", "date"])
    df["LowVol_60"] = (
        df.groupby("stock_id")["ret"]
        .transform(lambda s: s.rolling(window=window, min_periods=window).std())
        * -1.0
    )
    return df


def compute_beta_star50(df: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """
    Compute Beta_STAR50_60 using rolling covariance with STAR50 returns.

    For each stock:
        beta_t = Cov(ret, ret_m) / Var(ret_m)
    where ret_m is STAR50 daily return, computed over the past `window` days.
    """
    df = df.sort_values(["stock_id", "date"])

    def rolling_beta(sub: pd.DataFrame) -> pd.Series:
        r = sub["ret"]
        rm = sub["ret_m"]

        # Rolling means
        mean_r = r.rolling(window, min_periods=window).mean()
        mean_rm = rm.rolling(window, min_periods=window).mean()

        # Rolling covariance and variance
        cov = ((r - mean_r) * (rm - mean_rm)).rolling(window, min_periods=window).mean()
        var_m = (rm - mean_rm).pow(2).rolling(window, min_periods=window).mean()

        beta = cov / var_m
        return beta

    df["Beta_STAR50_60"] = (
        df.groupby("stock_id", group_keys=False)
        .apply(rolling_beta)
        .reset_index(level=0, drop=True)
    )

    return df


def compute_liquidity_factors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute LIQ_Amihud_20 and LIQ_Turnover_20.

    LIQ_Amihud_20:
        -mean(|ret| / amount) over the past 20 days.
        Higher is better (more liquid).

    LIQ_Turnover_20:
        mean(turnover_ratio) over the past 20 days.
    """
    df = df.sort_values(["stock_id", "date"])

    def amihud(s_ret: pd.Series, s_amt: pd.Series) -> pd.Series:
        # Avoid division by zero
        x = np.abs(s_ret) / s_amt.replace({0: np.nan})
        return x.rolling(window=20, min_periods=20).mean() * -1.0

    group = df.groupby("stock_id")
    df["LIQ_Amihud_20"] = group.apply(
        lambda g: amihud(g["ret"], g["amount"])
    ).reset_index(level=0, drop=True)

    if "turnover_ratio" in df.columns:
        df["LIQ_Turnover_20"] = (
            group["turnover_ratio"]
            .transform(lambda s: s.rolling(window=20, min_periods=20).mean())
        )
    else:
        df["LIQ_Turnover_20"] = np.nan

    return df


def compute_value_factors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute value factors: Value_PB, Value_PS, Value_PE, Value_PCF.

    Each defined as 1 / (corresponding ratio).
    """
    for col_src, col_dst in [
        ("pb", "Value_PB"),
        ("ps", "Value_PS"),
        ("pe", "Value_PE"),
        ("pcf", "Value_PCF"),
    ]:
        if col_src in df.columns:
            df[col_dst] = 1.0 / df[col_src].replace({0: np.nan})
        else:
            df[col_dst] = np.nan

    return df


def compute_all_factors(
    panel_path: str = DEFAULT_PANEL_PATH,
    index_panel_path: str = DEFAULT_INDEX_PANEL_PATH,
    factor_universe_path: str = DEFAULT_FACTOR_UNIVERSE_PATH,
    out_path: Optional[str] = DEFAULT_OUT_PATH,
) -> pd.DataFrame:
    """
    High-level entry point to compute all factors in factor_universe_v2
    given the preprocessed stock panel and index panel.

    Steps:
        1) Load panels
        2) Add stock daily returns
        3) Merge STAR50 returns
        4) Compute:
            - MOM_60_5, MOM_20_5, REV_5
            - LowVol_60
            - Beta_STAR50_60
            - LIQ_Amihud_20, LIQ_Turnover_20
            - Value_PB, Value_PS, Value_PE, Value_PCF
        5) Save factor panel to parquet if out_path is provided.
    """
    # Load factor universe (for validation or future extension)
    _ = load_factor_universe(factor_universe_path)

    # Load panels
    stock_panel, index_panel = load_panels(panel_path, index_panel_path)

    # 1) daily returns for stocks
    df = add_daily_returns(stock_panel)

    # 2) STAR50 market returns and merge
    star50 = get_star50_returns(index_panel)
    df = df.merge(star50, on="date", how="left")

    # 3) momentum and reversal
    df = compute_momentum_and_reversal(df)

    # 4) low volatility
    df = compute_lowvol(df, window=60)

    # 5) beta vs STAR50
    df = compute_beta_star50(df, window=60)

    # 6) liquidity factors
    df = compute_liquidity_factors(df)

    # 7) value factors
    df = compute_value_factors(df)

    # Optionally save
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        df.to_parquet(out_path, index=False)
        print(f"[factor_engine] Saved factor panel to {out_path}")

    return df
