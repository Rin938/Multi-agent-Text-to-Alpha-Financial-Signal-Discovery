# src/nodes/summary_node.py

from typing import Dict, Any, List

import numpy as np
import pandas as pd


# Columns that are definitely *not* factor columns
NON_FACTOR_COLS = {
    # identifiers / non-factor fields
    "date",
    "stock_id",
    "name",
    # return-like columns (targets for evaluation, not factors)
    "ret",
    "ret_m",
    "ret_1d",
    "ret_5d",
    "ret_fwd_5",
    "fwd_ret_1_5",
    # raw price-level fields that we do not treat as style factors
    "prev_close",
    "open",
    "high",
    "low",
    "close",
    # single-day price changes: too close to the return target, not style factors
    "pct_change",
    "price_change",

    # 规模与成交相关
    "volume",
    "vwap",
    "turnover_ratio",
    "total_mktcap",
    "float_mktcap",
    "amount",
    "float_shares",
    "total_shares",

    # 估值原始字段
    "pe",
    "pb",
    "ps",
    "pcf",

    # fundamentals
    "fa_profit_ttm",
    "fa_operactcashflow_ttm"
}


def infer_factor_columns(df: pd.DataFrame) -> List[str]:
    """
    Infer factor columns from a window DataFrame.

    This function assumes:
    - There are some numeric columns corresponding to factors.
    - Columns listed in NON_FACTOR_COLS are not factors.
    - We only keep numeric columns as candidates.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    factor_cols = [c for c in numeric_cols if c not in NON_FACTOR_COLS]
    return factor_cols


def compute_factor_stats(
    window_data: pd.DataFrame,
    today_cross_section: pd.DataFrame,
    factor_cols: List[str],
) -> Dict[str, Any]:
    """
    Compute factor-wise statistics over the 60-day window.

    For each factor, we compute:
      - cs_std: cross-sectional std on the last day (today)
      - ic_mean: mean daily Spearman IC over the window
      - ic_std:  std of daily IC series
      - ic_n_days: number of days used for IC

    IC is computed using a forward return column (prefer fwd_ret_1_5)
    and is restricted to dates that are at least 5 trading days before
    the end of the window to avoid look-ahead bias for a 1->5d horizon.
    """
    # --- choose the forward-return column for IC ---
    # Prefer fwd_ret_1_5; fall back to older names if needed.
    possible_ret_cols = ["fwd_ret_1_5", "ret_fwd_5", "ret_5d", "ret"]
    ret_col = None
    for col in possible_ret_cols:
        if col in window_data.columns:
            ret_col = col
            break

    # Sort by date to define the window end
    wd = window_data.sort_values("date").copy()

    # Prepare IC computation only once
    if ret_col is not None:
        # Drop rows with NaN target
        wd = wd.replace([np.inf, -np.inf], np.nan)
        wd = wd.dropna(subset=[ret_col])

        all_dates = np.sort(wd["date"].unique())
        # For a 1->5d horizon, we can only safely use dates up to T-5
        if len(all_dates) > 5:
            cutoff_date = all_dates[-6]  # index -1 is T, so -6 is T-5
            wd_ic = wd[wd["date"] <= cutoff_date]
        else:
            wd_ic = pd.DataFrame(columns=wd.columns)
    else:
        wd_ic = pd.DataFrame(columns=wd.columns)

    factor_stats: Dict[str, Any] = {}

    for f in factor_cols:
        stats: Dict[str, Any] = {}

        # --- cross-sectional std on the last day (today) ---
        if f in today_cross_section.columns:
            cs = today_cross_section[f].replace([np.inf, -np.inf], np.nan).dropna()
            stats["cs_std"] = float(cs.std(ddof=0)) if len(cs) > 1 else None
        else:
            stats["cs_std"] = None

        # --- daily IC series over the window, if possible ---
        ic_values: List[float] = []
        if ret_col is not None and f in wd_ic.columns and not wd_ic.empty:
            # Group by date and compute cross-sectional Spearman IC
            for _, group in wd_ic[["date", f, ret_col]].dropna().groupby("date"):
                x = group[f].replace([np.inf, -np.inf], np.nan)
                y = group[ret_col].replace([np.inf, -np.inf], np.nan)
                valid = x.notna() & y.notna()
                if valid.sum() < 5:
                    continue
                x_valid = x[valid]
                y_valid = y[valid]
                if x_valid.nunique() <= 1 or y_valid.nunique() <= 1:
                    continue
                ic = x_valid.rank().corr(y_valid.rank())
                if pd.notna(ic):
                    ic_values.append(ic)

        if ic_values:
            ic_arr = np.array(ic_values, dtype=float)
            stats["ic_mean"] = float(ic_arr.mean())
            stats["ic_std"] = float(ic_arr.std(ddof=0)) if len(ic_arr) > 1 else 0.0
            stats["ic_n_days"] = int(len(ic_arr))
        else:
            stats["ic_mean"] = None
            stats["ic_std"] = None
            stats["ic_n_days"] = 0

        factor_stats[f] = stats

    return factor_stats


def compute_stock_factor_snapshot(
    today_cross_section: pd.DataFrame,
    factor_cols: List[str],
) -> Dict[str, Any]:
    """
    For each stock at date t, compute:
      - z-scores for each factor (using cross-sectional mean/std)
      - quantiles for each factor (cross-sectional rank pct)
      - optional baseline_score placeholder (can be filled later)
    """
    snap: Dict[str, Any] = {}

    df = today_cross_section.copy()
    # Ensure we have stock_id
    if "stock_id" not in df.columns:
        raise ValueError("today_cross_section must contain 'stock_id' column.")

    # Compute z-score and quantile per factor
    for f in factor_cols:
        if f not in df.columns:
            continue
        x = df[f].replace([np.inf, -np.inf], np.nan)
        mean = x.mean()
        std = x.std(ddof=0)
        if std and std > 0:
            z = (x - mean) / std
        else:
            z = pd.Series(0.0, index=df.index)

        q = x.rank(pct=True)

        df[f"_z_{f}"] = z
        df[f"_q_{f}"] = q

    for _, row in df.iterrows():
        sid = row["stock_id"]
        z_scores: Dict[str, float] = {}
        quantiles: Dict[str, float] = {}

        for f in factor_cols:
            z_col = f"_z_{f}"
            q_col = f"_q_{f}"
            if z_col in row and pd.notna(row[z_col]):
                z_scores[f] = float(row[z_col])
            if q_col in row and pd.notna(row[q_col]):
                quantiles[f] = float(row[q_col])

        snap[sid] = {
            "z_scores": z_scores,
            "quantiles": quantiles,
            # You can later define a simple baseline_score here if needed
            "baseline_score": None,
        }

    return snap


def compute_market_snapshot(index_panel: pd.DataFrame, date: pd.Timestamp) -> Dict[str, Any]:
    """
    Compute simple market-level statistics from index_panel.

    This is a very lightweight version:
      - 20d return of STAR50
      - 20d realized volatility of STAR50
      - 60d drawdown of STAR50

    You can expand this later if needed.
    """
    if index_panel.empty:
        return {}

    df = index_panel.copy()
    df = df.sort_values("date")
    df = df[df["date"] <= date]

    snapshot: Dict[str, Any] = {}

    for idx_name in ["STAR50", "CSI", "HS300"]:
        sub = df[df["index_name"] == idx_name].copy()
        if sub.empty:
            continue
        # 20d return
        sub["ret_1d"] = sub["close"].pct_change()
        sub["cum_close"] = sub["close"]
        last_20 = sub.tail(20)
        if len(last_20) >= 2:
            r_20 = last_20["close"].iloc[-1] / last_20["close"].iloc[0] - 1.0
            vol_20 = last_20["ret_1d"].std(ddof=0) * np.sqrt(252.0)
        else:
            r_20 = None
            vol_20 = None

        # 60d drawdown
        last_60 = sub.tail(60)
        if not last_60.empty:
            max_close = last_60["close"].cummax()
            drawdown = last_60["close"] / max_close - 1.0
            dd_60 = float(drawdown.min())
        else:
            dd_60 = None

        snapshot[idx_name] = {
            "ret_20d": float(r_20) if r_20 is not None else None,
            "vol_20d": float(vol_20) if vol_20 is not None else None,
            "drawdown_60d": dd_60,
        }

    return snapshot


def summary_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    SummaryNode:
    - Input: state with `window_data`, `today_cross_section`, and optional `index_panel`.
    - Output: add `summary` field with factor-wise and stock-wise statistics.

    This node is deterministic and does not call any LLM.
    """
    window_data: pd.DataFrame = state["window_data"]
    today_cs: pd.DataFrame = state["today_cross_section"]
    index_panel: pd.DataFrame = state.get("index_panel", pd.DataFrame())

    factor_cols = infer_factor_columns(window_data)

    factor_stats = compute_factor_stats(
        window_data=window_data,
        today_cross_section=today_cs,
        factor_cols=factor_cols,
    )
    stock_snapshot = compute_stock_factor_snapshot(
        today_cross_section=today_cs,
        factor_cols=factor_cols,
    )
    market_snapshot = compute_market_snapshot(index_panel=index_panel, date=state["date"])

    summary = {
        "factor_stats": factor_stats,
        "stock_factor_snapshot": stock_snapshot,
        "market_snapshot": market_snapshot,
        "meta": {
            "factor_cols": factor_cols,
            "core_factor_cols": factor_cols,
            "window_start": str(window_data["date"].min()),
            "window_end": str(window_data["date"].max()),
        },
    }

    # We return a partial update to the state
    return {"summary": summary}
