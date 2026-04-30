# src/nodes/ranking_node.py

from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import json
from pathlib import Path

FACTOR_DIR_PATH = Path("src/configs/factor_direction_map.json")
with open(FACTOR_DIR_PATH, "r", encoding="utf-8") as f:
    FACTOR_DIRECTION = json.load(f)

# ----------------------------
# Fundamental vs Technical factor split
# ----------------------------
FUND_PREFIXES = ("fa_", "val_", "yoy_")
FUND_EXACT = {"FCF_yield", "profit_to_mktcap", "cfo_to_mktcap", "grossprofitmargin_ttm2"}

def _is_fundamental(f: str) -> bool:
    return f.startswith(FUND_PREFIXES) or (f in FUND_EXACT)

# ----------------------------
# Frozen scoring mechanics (for A/B fairness)
# ----------------------------
# You asked to freeze: winsor_p_fund / min_cov_fund / gamma_tech / min_factors_per_stock
# I also freeze winsor_p_tech + min_cov_tech to keep "scoring function" fully deterministic.
DO_WINSOR = True
WINSOR_P_TECH = 0.01
WINSOR_P_FUND = 0.02

MIN_COV_TECH = 0.80
MIN_COV_FUND = 0.60

GAMMA_TECH = 0.25
MIN_FACTORS_PER_STOCK = 3

# Soft coverage downweight (NOT asked to freeze, but I recommend freezing too for A/B stability)
# If you really want LLM to vary them, you can read from strategy_spec; but for clean A/B, keep fixed.
ALPHA_TECH = 0.0
ALPHA_FUND = 0.5

# ----------------------------
# Utilities
# ----------------------------
def _sanitize(series: pd.Series) -> pd.Series:
    return series.replace([np.inf, -np.inf], np.nan)

def _winsorize(series: pd.Series, p: float = 0.01) -> pd.Series:
    x = _sanitize(series)
    if x.notna().sum() == 0:
        return x
    lo = x.quantile(p)
    hi = x.quantile(1 - p)
    return x.clip(lower=lo, upper=hi)

def _zscore(series: pd.Series) -> pd.Series:
    """
    Cross-sectional z-score. NaN stays NaN.
    constant/all-NaN -> zeros (stable)
    """
    x = _sanitize(series)
    mean = x.mean()
    std = x.std(ddof=0)
    if std and std > 0:
        return (x - mean) / std
    return pd.Series(0.0, index=series.index)

def _cs_impute_median(series: pd.Series) -> pd.Series:
    x = _sanitize(series)
    if x.notna().sum() == 0:
        return x
    med = x.median()
    return x.fillna(med)

def _coverage(series: pd.Series) -> float:
    x = _sanitize(series)
    return float(x.notna().mean())

# ----------------------------
# Main node
# ----------------------------
def ranking_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministic cross-sectional ranking.

    Key policy (optimized for "fundamentals help, not hurt"):
    1) Direction ALWAYS applied from factor_direction_map (convert to "higher is better").
    2) Tech: winsorize + CS median impute (stable & near full coverage).
    3) Fund: winsorize, DO NOT impute (preserve info-availability / PIT reality).
    4) Factor-level coverage gates exist; fund gate is looser (frozen).
    5) Scoring: per-stock denom normalization + ONLY penalize missing TECH coverage.
       -> fund missing does NOT systematically push score down.
    6) Add ranking_diagnostics (avg_used_factors etc.) for A/B explainability.
    """
    df: pd.DataFrame = state["today_cross_section"].copy()
    strategy_spec: Dict[str, Any] = state.get("strategy_spec", {}) or {}

    selected: List[str] = strategy_spec.get("selected_factors", []) or []
    weights_raw: Dict[str, float] = strategy_spec.get("factor_weights", {}) or {}

    if "date" not in df.columns or "stock_id" not in df.columns:
        raise ValueError("today_cross_section must contain 'date' and 'stock_id' columns.")

    if not selected or not weights_raw:
        df["score"] = 0.0
        df = df.sort_values(["date", "stock_id"])
        df["rank"] = np.arange(1, len(df) + 1)
        return {
            "ranking": df[["date", "stock_id", "score", "rank"]].copy(),
            "ranking_diagnostics": {
                "avg_used_factors": 0.0,
                "median_used_factors": 0.0,
                "avg_coverage_ratio": 0.0,
                "pct_gated_by_min_factors": 0.0,
                "n_factors_active_today": 0,
                "min_factors_per_stock": int(MIN_FACTORS_PER_STOCK),
                "gamma_tech": float(GAMMA_TECH),
                "winsor_p_fund": float(WINSOR_P_FUND),
                "min_cov_fund": float(MIN_COV_FUND),
            },
        }

    # Debug flags (not part of scoring mechanics; safe to leave configurable)
    debug_drop = bool(strategy_spec.get("debug_drop_report", False))
    debug = bool(strategy_spec.get("debug", False))

    # ----------------------------
    # keep only usable weights (selected + exists in df)
    # ----------------------------
    weights: Dict[str, float] = {}
    for f in selected:
        if f in weights_raw and f in df.columns:
            w = float(weights_raw[f])
            if w != 0.0:
                weights[f] = w

    if not weights:
        df["score"] = 0.0
        df = df.sort_values(["date", "stock_id"])
        df["rank"] = np.arange(1, len(df) + 1)
        return {
            "ranking": df[["date", "stock_id", "score", "rank"]].copy(),
            "ranking_diagnostics": {
                "avg_used_factors": 0.0,
                "median_used_factors": 0.0,
                "avg_coverage_ratio": 0.0,
                "pct_gated_by_min_factors": 0.0,
                "n_factors_active_today": 0,
                "min_factors_per_stock": int(MIN_FACTORS_PER_STOCK),
                "gamma_tech": float(GAMMA_TECH),
                "winsor_p_fund": float(WINSOR_P_FUND),
                "min_cov_fund": float(MIN_COV_FUND),
            },
        }

    # ----------------------------
    # Build z-scores with coverage handling
    # ----------------------------
    z_cols: List[Tuple[str, str]] = []
    dropped: List[Tuple[str, float, str]] = []

    # denom for tech shrink
    denom_full_tech = sum(abs(w) for f, w in weights.items() if not _is_fundamental(f))
    if denom_full_tech <= 0:
        denom_full_tech = 1.0  # avoid div-by-zero; means shrink has no effect

    # full denom for diagnostics coverage_ratio (all factors)
    denom_full_all = sum(abs(w) for w in weights.values())
    if denom_full_all <= 0:
        denom_full_all = 1.0

    for f, w in weights.items():
        x0 = df[f]

        # (1) direction -> "higher is better"
        direction = float(FACTOR_DIRECTION.get(f, 1.0))
        x = _sanitize(x0) * direction

        # (2) winsor (frozen)
        if DO_WINSOR:
            p = WINSOR_P_FUND if _is_fundamental(f) else WINSOR_P_TECH
            x = _winsorize(x, p=p)

        # (3) missing policy
        if not _is_fundamental(f):
            x = _cs_impute_median(x)  # tech: impute
        # fund: keep NaN

        # (4) coverage gates (frozen)
        cov = _coverage(x)
        cov_min = MIN_COV_FUND if _is_fundamental(f) else MIN_COV_TECH
        tp = "fund" if _is_fundamental(f) else "tech"

        if cov < cov_min:
            dropped.append((f, cov, tp))
            continue

        # (5) zscore
        z_col = f"_z_{f}"
        df[z_col] = _zscore(x)
        z_cols.append((f, z_col))

        if debug and f in ["fa_debttoasset", "yoy_assets", "LIQ_Amihud_20"]:
            print(
                f"[debug] {f}: dir={direction}, cov={cov:.2%}, "
                f"nan_raw={df[f].isna().mean():.2%}, nan_z={df[z_col].isna().mean():.2%}"
            )

    if not z_cols:
        df["score"] = 0.0
        df = df.sort_values("stock_id")
        df["rank"] = np.arange(1, len(df) + 1)
        if debug_drop and dropped:
            print("[debug] dropped factors (low coverage):")
            for f, cov, tp in sorted(dropped, key=lambda t: t[1]):
                print(f"  - {f} ({tp}) cov={cov:.2%}")
        return {
            "ranking": df[["date", "stock_id", "score", "rank"]].copy(),
            "ranking_diagnostics": {
                "avg_used_factors": 0.0,
                "median_used_factors": 0.0,
                "avg_coverage_ratio": 0.0,
                "pct_gated_by_min_factors": 1.0,
                "n_factors_active_today": 0,
                "min_factors_per_stock": int(MIN_FACTORS_PER_STOCK),
                "gamma_tech": float(GAMMA_TECH),
                "winsor_p_fund": float(WINSOR_P_FUND),
                "min_cov_fund": float(MIN_COV_FUND),
                "n_factors_dropped_low_cov": int(len(dropped)),
            },
        }

    if debug_drop and dropped:
        print("[debug] dropped factors (low coverage):")
        for f, cov, tp in sorted(dropped, key=lambda t: t[1]):
            print(f"  - {f} ({tp}) cov={cov:.2%}")

    # ----------------------------
    # Composite score
    # ----------------------------
    score_num = pd.Series(0.0, index=df.index)
    score_den = pd.Series(0.0, index=df.index)   # denom for base normalization (all factors)
    used_count = pd.Series(0.0, index=df.index)

    tech_den = pd.Series(0.0, index=df.index)    # realized tech denom (for tech-missing shrink)

    for f, z_col in z_cols:
        w = float(weights.get(f, 0.0))
        if w == 0.0:
            continue

        z = df[z_col]
        mask = z.notna().astype(float)

        # factor-level coverage scalar (post processing)
        cov_f = float(mask.mean())

        # soft weight adjust (fixed for A/B stability)
        if _is_fundamental(f):
            w_eff = w * (cov_f ** ALPHA_FUND)
        else:
            w_eff = w * (cov_f ** ALPHA_TECH)

        score_num = score_num + w_eff * z.fillna(0.0)
        score_den = score_den + abs(w_eff) * mask
        used_count = used_count + mask

        if not _is_fundamental(f):
            tech_den = tech_den + abs(w_eff) * mask

    # base normalized score (per-stock, missing-aware)
    base = np.where(score_den > 0, score_num / score_den, 0.0)
    base = pd.Series(base, index=df.index)

    # tech-missing shrink (frozen)
    ratio_tech = (tech_den / float(denom_full_tech)).clip(lower=0.0, upper=1.0)
    shrink_tech = ratio_tech.pow(GAMMA_TECH) if GAMMA_TECH > 0 else 1.0

    score = base * shrink_tech

    # per-stock min factor gate (frozen)
    score = score.where(used_count >= float(MIN_FACTORS_PER_STOCK), 0.0)
    df["score"] = score

    # ----------------------------
    # Diagnostics (for A/B explainability)
    # ----------------------------
    # "coverage_ratio" for all factors, per stock, based on realized denom contribution
    coverage_ratio = (score_den / float(denom_full_all)).clip(lower=0.0, upper=1.0)

    ranking_diagnostics = {
        "avg_used_factors": float(used_count.mean()),
        "median_used_factors": float(used_count.median()),
        "avg_coverage_ratio": float(coverage_ratio.mean()),
        "pct_gated_by_min_factors": float((used_count < float(MIN_FACTORS_PER_STOCK)).mean()),
        "n_factors_active_today": int(len(z_cols)),
        "n_factors_dropped_low_cov": int(len(dropped)),
        "min_factors_per_stock": int(MIN_FACTORS_PER_STOCK),
        "gamma_tech": float(GAMMA_TECH),
        "winsor_p_fund": float(WINSOR_P_FUND),
        "min_cov_fund": float(MIN_COV_FUND),
        "winsor_p_tech": float(WINSOR_P_TECH),
        "min_cov_tech": float(MIN_COV_TECH),
        "alpha_fund": float(ALPHA_FUND),
        "alpha_tech": float(ALPHA_TECH),
    }

    # ----------------------------
    # Rank
    # ----------------------------
    df = df.sort_values("score", ascending=False)
    df["rank"] = np.arange(1, len(df) + 1)

    return {
        "ranking": df[["date", "stock_id", "score", "rank"]].copy(),
        "ranking_diagnostics": ranking_diagnostics,
    }
