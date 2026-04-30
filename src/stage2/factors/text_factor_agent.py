from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


FACTOR_SCORE_COLUMNS = [
    "earnings_signal_score",
    "growth_signal_score",
    "profitability_signal_score",
    "risk_signal_score",
    "financing_signal_score",
    "innovation_signal_score",
    "shareholder_alignment_signal_score",
    "governance_quality_signal_score",
]

FACTOR_AGG_COLUMNS = [
    "earnings_signal_agg",
    "growth_signal_agg",
    "profitability_signal_agg",
    "risk_signal_agg",
    "financing_signal_agg",
    "innovation_signal_agg",
    "shareholder_alignment_signal_agg",
    "governance_quality_signal_agg",
]

DEFAULT_FACTOR_WEIGHTS = {
    "earnings_signal_score": 1.00,
    "growth_signal_score": 0.90,
    "profitability_signal_score": 1.00,
    "risk_signal_score": 1.00,
    "financing_signal_score": 0.50,
    "innovation_signal_score": 0.60,
    "shareholder_alignment_signal_score": 0.40,
    "governance_quality_signal_score": 0.30,
}


def load_summary_panel(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["stock_id"] = df["stock_id"].astype(str)
    return df


def ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    for col in FACTOR_SCORE_COLUMNS:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = out[col].fillna(0.0).astype(float).clip(-1.0, 1.0)

    for col in FACTOR_AGG_COLUMNS:
        if col not in out.columns:
            out[col] = 0
        out[col] = out[col].fillna(0).astype(int).clip(-1, 1)

    default_float_cols = [
        "avg_materiality_score",
        "max_materiality_score",
        "avg_confidence",
    ]
    for col in default_float_cols:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = out[col].fillna(0.0).astype(float)

    default_int_cols = [
        "n_docs_in_window",
        "n_report_docs_in_window",
        "n_event_docs_in_window",
        "n_governance_docs_in_window",
        "anchor_surface_n_docs_total",
        "anchor_surface_n_report_docs",
        "anchor_surface_n_event_docs",
        "anchor_surface_n_governance_docs",
    ]
    for col in default_int_cols:
        if col not in out.columns:
            out[col] = 0
        out[col] = out[col].fillna(0).astype(int)

    return out


def build_doc_presence_multiplier(
    n_docs_in_window: pd.Series,
    max_multiplier: float = 1.15,
) -> pd.Series:
    """
    Mild uplift for richer text coverage, but capped.
    """
    x = n_docs_in_window.fillna(0).astype(float)
    mult = 1.0 + 0.05 * np.log1p(x)
    return mult.clip(upper=max_multiplier)


def build_report_share_multiplier(
    n_report_docs: pd.Series,
    n_docs: pd.Series,
    max_multiplier: float = 1.10,
) -> pd.Series:
    """
    Mild uplift if the rolling text window contains more report-style docs.
    """
    denom = n_docs.replace(0, np.nan).astype(float)
    share = (n_report_docs.astype(float) / denom).fillna(0.0)
    mult = 1.0 + 0.10 * share
    return mult.clip(upper=max_multiplier)


def build_materiality_multiplier(
    avg_materiality_score: pd.Series,
    min_multiplier: float = 0.90,
    max_multiplier: float = 1.10,
) -> pd.Series:
    """
    Mild multiplier around 1.0 based on average materiality.
    """
    x = avg_materiality_score.fillna(0.0).astype(float).clip(0.0, 1.0)
    mult = 0.90 + 0.20 * x
    return mult.clip(lower=min_multiplier, upper=max_multiplier)


def compute_text_factor_core_score(
    df: pd.DataFrame,
    factor_weights: Dict[str, float] | None = None,
) -> pd.DataFrame:
    out = df.copy()
    factor_weights = factor_weights or DEFAULT_FACTOR_WEIGHTS

    out["text_factor_core_score"] = 0.0
    for col in FACTOR_SCORE_COLUMNS:
        w = float(factor_weights.get(col, 0.0))
        out["text_factor_core_score"] += w * out[col]

    return out


def compute_text_factor_panel(
    summary_df: pd.DataFrame,
    factor_weights: Dict[str, float] | None = None,
) -> pd.DataFrame:
    out = ensure_columns(summary_df)

    out = compute_text_factor_core_score(out, factor_weights=factor_weights)

    out["doc_presence_multiplier"] = build_doc_presence_multiplier(out["n_docs_in_window"])
    out["report_share_multiplier"] = build_report_share_multiplier(
        out["n_report_docs_in_window"],
        out["n_docs_in_window"],
    )
    out["materiality_multiplier"] = build_materiality_multiplier(out["avg_materiality_score"])

    # This is still a factor-layer score, not a final rank.
    out["text_total_score_raw"] = (
        out["text_factor_core_score"]
        * out["doc_presence_multiplier"]
        * out["report_share_multiplier"]
        * out["materiality_multiplier"]
    )

    # Add simple interpretation hooks
    factor_name_map = {
        "earnings_signal_score": "earnings",
        "growth_signal_score": "growth",
        "profitability_signal_score": "profitability",
        "risk_signal_score": "risk",
        "financing_signal_score": "financing",
        "innovation_signal_score": "innovation",
        "shareholder_alignment_signal_score": "shareholder_alignment",
        "governance_quality_signal_score": "governance_quality",
    }

    pos_drivers = []
    neg_drivers = []

    for _, row in out.iterrows():
        vals = {factor_name_map[c]: float(row[c]) for c in FACTOR_SCORE_COLUMNS}
        pos_sorted = sorted(vals.items(), key=lambda kv: kv[1], reverse=True)
        neg_sorted = sorted(vals.items(), key=lambda kv: kv[1])

        pos_driver = pos_sorted[0][0] if pos_sorted[0][1] > 0 else None
        neg_driver = neg_sorted[0][0] if neg_sorted[0][1] < 0 else None

        pos_drivers.append(pos_driver)
        neg_drivers.append(neg_driver)

    out["dominant_positive_driver"] = pos_drivers
    out["dominant_negative_driver"] = neg_drivers

    front_cols = [
        "date",
        "stock_id",
        "lookback_days",
        "window_start",
        "window_end",
        "n_docs_in_window",
        "n_report_docs_in_window",
        "n_event_docs_in_window",
        "n_governance_docs_in_window",
        "avg_materiality_score",
        "max_materiality_score",
        "avg_confidence",
    ]

    model_cols = [
        "text_factor_core_score",
        "doc_presence_multiplier",
        "report_share_multiplier",
        "materiality_multiplier",
        "text_total_score_raw",
        "dominant_positive_driver",
        "dominant_negative_driver",
    ]

    tail_cols = [
        "summary_concat",
        "top_evidence",
        "doc_titles_top",
        "doc_types_in_window",
        "doc_groups_in_window",
        "anchor_surface_n_docs_total",
        "anchor_surface_n_report_docs",
        "anchor_surface_n_event_docs",
        "anchor_surface_n_governance_docs",
    ]

    ordered_cols = (
        [c for c in front_cols if c in out.columns]
        + [c for c in FACTOR_SCORE_COLUMNS if c in out.columns]
        + [c for c in FACTOR_AGG_COLUMNS if c in out.columns]
        + [c for c in model_cols if c in out.columns]
        + [c for c in tail_cols if c in out.columns]
    )

    out = out[ordered_cols].sort_values(["date", "stock_id"]).reset_index(drop=True)
    return out


def summarize_output(df: pd.DataFrame) -> None:
    print("rows:", len(df))
    print("stocks:", df["stock_id"].nunique())
    print("dates:", df["date"].nunique())
    print("avg text_factor_core_score:", round(df["text_factor_core_score"].mean(), 4))
    print("avg text_total_score_raw:", round(df["text_total_score_raw"].mean(), 4))
    print("avg n_docs_in_window:", round(df["n_docs_in_window"].mean(), 3))


def main():
    parser = argparse.ArgumentParser(description="Build text factor panel from stock-day text summary.")
    parser.add_argument(
        "--summary-path",
        type=str,
        default="data/stage2/mode_a_time_subset/stock_day_text_summary_time_subset.parquet",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="data/stage2/mode_a_time_subset/text_factor_panel_time_subset.parquet",
    )
    args = parser.parse_args()

    summary_df = load_summary_panel(args.summary_path)
    factor_panel_df = compute_text_factor_panel(summary_df)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    factor_panel_df.to_parquet(output_path, index=False)

    summarize_output(factor_panel_df)
    print("saved:", output_path)


if __name__ == "__main__":
    main()