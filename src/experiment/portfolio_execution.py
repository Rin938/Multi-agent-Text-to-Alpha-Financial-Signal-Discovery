# src/experiment/portfolio_execution.py

from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd


def _safe_float(x: Any, default: float) -> float:
    """Utility to safely cast to float with a default."""
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def build_portfolio_from_spec(
    ranking: pd.DataFrame,
    trade_spec: Dict[str, Any],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Build a deterministic candidate long-only portfolio from:
      - ranking: DataFrame with columns [date, stock_id, score, rank]
      - trade_spec: dict from TradingAgent:
          {
            "top_k": int,
            "weighting_scheme": "equal_weight" | "score_proportional" | "concentrated_top_half",
            "max_single_weight": float,
            "min_single_weight": float,
            "cash_weight": float,
            "notes": str
          }

    Returns:
      - portfolio_df: DataFrame with columns [date, stock_id, weight, score, rank]
      - risk_summary: Dict with simple concentration / exposure metrics.
    """
    if ranking.empty:
        raise ValueError("Ranking DataFrame is empty in portfolio execution.")

    # Use the first date in this ranking slice as the portfolio date.
    # (Stage-1 currently runs one date at a time.)
    date_values = ranking["date"].unique()
    if len(date_values) != 1:
        raise ValueError(
            f"Expected ranking for a single date, got {len(date_values)} dates."
        )
    as_of_date = date_values[0]

    # Sort by rank ascending (1 = best)
    ranking = ranking.sort_values("rank").reset_index(drop=True)

    # Extract trade spec fields with safeguards
    top_k = trade_spec.get("top_k", 15)
    try:
        top_k = int(top_k)
    except (TypeError, ValueError):
        top_k = 15
    top_k = max(1, min(top_k, len(ranking)))  # cannot exceed available names

    weighting_scheme = trade_spec.get("weighting_scheme", "equal_weight")
    max_single_weight = _safe_float(trade_spec.get("max_single_weight", 0.1), 0.1)
    min_single_weight = _safe_float(trade_spec.get("min_single_weight", 0.0), 0.0)
    cash_weight = _safe_float(trade_spec.get("cash_weight", 0.0), 0.0)

    # Clip to safe ranges
    max_single_weight = max(0.0, min(0.2, max_single_weight))
    min_single_weight = max(0.0, min(min_single_weight, max_single_weight))
    cash_weight = max(0.0, min(0.3, cash_weight))

    investable_weight = max(0.0, 1.0 - cash_weight)

    # Select the top_k names
    top = ranking.head(top_k).copy()
    scores = top["score"].to_numpy(dtype=float)

    # Initialize raw weights according to scheme
    if weighting_scheme == "equal_weight":
        raw = np.ones_like(scores)
    elif weighting_scheme in ("score_proportional", "concentrated_top_half"):
        # Normalize scores to be non-negative
        s_min = np.nanmin(scores)
        # If all scores are equal, fall back to equal-weight
        if np.allclose(scores, scores[0]) or np.isnan(s_min):
            raw = np.ones_like(scores)
            weighting_scheme_effective = "equal_weight"
        else:
            shifted = scores - s_min
            shifted[shifted < 0] = 0.0
            if weighting_scheme == "score_proportional":
                raw = shifted
                weighting_scheme_effective = "score_proportional"
            else:
                # concentrated_top_half: put more mass on the best half by rank
                n = len(scores)
                half = max(1, n // 2)
                # Split into top-half and bottom-half
                raw = np.zeros_like(scores)
                top_half_scores = shifted[:half]
                bottom_half_scores = shifted[half:]

                if top_half_scores.sum() <= 0:
                    top_half_raw = np.ones_like(top_half_scores)
                else:
                    top_half_raw = top_half_scores

                if bottom_half_scores.size == 0:
                    bottom_half_raw = np.array([], dtype=float)
                elif bottom_half_scores.sum() <= 0:
                    bottom_half_raw = np.ones_like(bottom_half_scores)
                else:
                    bottom_half_raw = bottom_half_scores

                # Assign 70% weight to top half, 30% to bottom half
                top_half_raw = 0.7 * top_half_raw / top_half_raw.sum()
                if bottom_half_raw.size > 0:
                    bottom_half_raw = 0.3 * bottom_half_raw / bottom_half_raw.sum()

                raw[:half] = top_half_raw
                if bottom_half_raw.size > 0:
                    raw[half:] = bottom_half_raw

                weighting_scheme_effective = "concentrated_top_half"
    else:
        # Unknown scheme: fallback to equal-weight
        raw = np.ones_like(scores)
        weighting_scheme_effective = "equal_weight"

    if weighting_scheme == "equal_weight":
        weighting_scheme_effective = "equal_weight"

    # If raw is all zeros, fallback
    if not np.any(raw > 0):
        raw = np.ones_like(scores)
        weighting_scheme_effective = "equal_weight"

    # Normalize raw to sum to 1, then scale by investable_weight
    raw = raw / raw.sum()
    weights = raw * investable_weight

    # Apply max_single_weight constraint (softly)
    if max_single_weight > 0:
        weights = np.minimum(weights, max_single_weight)

    # Note: min_single_weight is treated as a soft hint, not hard constraint.
    # We record any violations in risk_summary instead of forcing feasibility.
    realized_min_weight = float(weights.min()) if len(weights) > 0 else 0.0
    realized_max_weight = float(weights.max()) if len(weights) > 0 else 0.0
    realized_stock_weight = float(weights.sum())

    top["weight"] = weights
    portfolio_df = top[["date", "stock_id", "score", "rank", "weight"]].copy()

    # Simple risk / concentration diagnostics
    if realized_stock_weight > 0:
        herfindahl = float((weights**2).sum())
        effective_n = 1.0 / herfindahl if herfindahl > 0 else float("nan")
    else:
        herfindahl = float("nan")
        effective_n = float("nan")

    risk_summary: Dict[str, Any] = {
        "date": as_of_date,
        "n_names": int(len(weights)),
        "investable_weight": investable_weight,
        "cash_weight": cash_weight,
        "weighting_scheme_requested": weighting_scheme,
        "weighting_scheme_effective": weighting_scheme_effective,
        "realized_stock_weight": realized_stock_weight,
        "realized_min_weight": realized_min_weight,
        "realized_max_weight": realized_max_weight,
        "herfindahl_index": herfindahl,
        "effective_n": effective_n,
        "min_single_weight_spec": min_single_weight,
        "max_single_weight_spec": max_single_weight,
        "spec_min_feasible": realized_min_weight >= min_single_weight - 1e-8,
        "note": "min_single_weight treated as soft constraint; no hard adjustment.",
    }

    return portfolio_df, risk_summary
