# src/nodes/evaluation_node.py

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def _compute_single_day_metrics(
    date: pd.Timestamp,
    today_cs: pd.DataFrame,
    ranking: pd.DataFrame,
    portfolio: pd.DataFrame,
    fwd_col: str = "fwd_ret_1_5",
) -> Dict[str, Any]:
    """
    Compute cross-sectional evaluation metrics for a single date.

    Assumptions:
    - `ranking` has columns: ['date', 'stock_id', 'score', 'rank'].
    - `today_cs` has columns: ['date', 'stock_id', fwd_col, ...].
    - `portfolio` has at least ['date', 'stock_id', 'weight'] for the same date.
    - `fwd_col` is the forward return over the horizon (e.g. t+1 -> t+5).

    Returns a JSON-able dict with IC, quantile returns, and portfolio return.
    """
    # Merge ranking with forward returns for the whole cross-section
    cs = ranking.merge(
        today_cs[["stock_id", fwd_col]],
        on="stock_id",
        how="left",
    )

    # Drop rows without score or forward return
    cs_valid = cs.dropna(subset=["score", fwd_col])

    n_valid = int(len(cs_valid))
    if n_valid < 5:
        # Too few names to compute meaningful stats
        return {
            "date": date,
            "n_valid": n_valid,
            "ic_pearson": np.nan,
            "ic_spearman": np.nan,
            "q_returns": None,
            "q_spread_Q5_Q1": np.nan,
            "portfolio_ret_1_5": np.nan,
            "fwd_col": fwd_col,
            "note": "too few valid names to compute metrics",
        }

    # IC and RankIC
    ic_pearson = cs_valid[["score", fwd_col]].corr(method="pearson").iloc[0, 1]
    ic_spearman = cs_valid[["score", fwd_col]].corr(method="spearman").iloc[0, 1]

    # Quantile portfolios (Q1..Q5) by score
    try:
        cs_valid = cs_valid.copy()
        cs_valid["quantile"] = pd.qcut(
            cs_valid["score"],
            q=5,
            labels=[1, 2, 3, 4, 5],
        )
        q_group = cs_valid.groupby("quantile")[fwd_col].mean()
        q_returns = {
            "Q1": float(q_group.get(1, np.nan)),
            "Q2": float(q_group.get(2, np.nan)),
            "Q3": float(q_group.get(3, np.nan)),
            "Q4": float(q_group.get(4, np.nan)),
            "Q5": float(q_group.get(5, np.nan)),
        }
        q_spread = q_returns["Q5"] - q_returns["Q1"]
    except Exception:
        # In odd cases qcut can fail (e.g. many ties); be robust
        q_returns = None
        q_spread = np.nan

    # Portfolio forward return over the same horizon
    port = portfolio.merge(
        today_cs[["stock_id", fwd_col]],
        on="stock_id",
        how="left",
    )
    port_valid = port.dropna(subset=[fwd_col, "weight"])
    if len(port_valid) == 0:
        portfolio_ret = np.nan
    else:
        portfolio_ret = float((port_valid["weight"] * port_valid[fwd_col]).sum())

    return {
        "date": date,
        "n_valid": n_valid,
        "ic_pearson": float(ic_pearson),
        "ic_spearman": float(ic_spearman),
        "q_returns": q_returns,
        "q_spread_Q5_Q1": float(q_spread),
        "portfolio_ret_1_5": portfolio_ret,
        "fwd_col": fwd_col,
        "note": None,
    }


def evaluation_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluation node to be used in the Stage-1 graph.

    Inputs expected in `state`:
      - 'date': current date (Timestamp)
      - 'today_cross_section': DataFrame with one row per stock on that date,
                               must contain a forward-return column (e.g. 'fwd_ret_1_5').
      - 'ranking': DataFrame with ['date', 'stock_id', 'score', 'rank'].
      - 'portfolio': final portfolio DataFrame with ['date', 'stock_id', 'weight'].

    Output:
      - 'evaluation': dict with IC, RankIC (ic_spearman), quantile returns, etc.

    NOTE:
      This node assumes that the forward-return column is already present in
      `today_cross_section` and **is not** used by any upstream agent.
      It conceptually represents evaluation at (t+5), not information available at t.
    """
    date = state.get("date")
    today_cs = state.get("today_cross_section")
    ranking = state.get("ranking")
    portfolio = state.get("portfolio")

    if today_cs is None or ranking is None or portfolio is None:
        raise ValueError("evaluation_node requires today_cross_section, ranking and portfolio.")

    fwd_col = "fwd_ret_1_5"
    if fwd_col not in today_cs.columns:
        # Graceful fallback: no evaluation possible yet
        eval_result = {
            "date": date,
            "n_valid": 0,
            "ic_pearson": np.nan,
            "ic_spearman": np.nan,
            "q_returns": None,
            "q_spread_Q5_Q1": np.nan,
            "portfolio_ret_1_5": np.nan,
            "fwd_col": fwd_col,
            "note": f"forward-return column '{fwd_col}' not found; please add it in signals/builder.",
        }
    else:
        eval_result = _compute_single_day_metrics(
            date=date,
            today_cs=today_cs,
            ranking=ranking,
            portfolio=portfolio,
            fwd_col=fwd_col,
        )

    new_state = {
        **state,
        "evaluation": eval_result,
    }
    return new_state
