from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


DEFAULT_LOOKBACK_DAYS = 60


FACTOR_COLUMNS = [
    "earnings_signal",
    "growth_signal",
    "profitability_signal",
    "risk_signal",
    "financing_signal",
    "innovation_signal",
    "shareholder_alignment_signal",
    "governance_quality_signal",
]


def _ensure_list(x):
    if isinstance(x, list):
        return x
    if isinstance(x, tuple):
        return list(x)
    if x is None:
        return []
    if hasattr(x, "tolist"):
        try:
            out = x.tolist()
            return out if isinstance(out, list) else [out]
        except Exception:
            pass
    if isinstance(x, str):
        x = x.strip()
        if not x:
            return []
        try:
            parsed = ast.literal_eval(x)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            return [x]
    if pd.isna(x):
        return []
    return [x]


def recency_weight(days_ago: int) -> float:
    """
    Simple piecewise recency weights for rolling text aggregation.
    """
    if days_ago <= 5:
        return 1.0
    if days_ago <= 20:
        return 0.7
    if days_ago <= 40:
        return 0.4
    return 0.2


def normalize_text(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    return s


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    wsum = weights.sum()
    if wsum <= 0:
        return float(np.mean(values))
    return float(np.sum(values * weights) / wsum)


def weighted_vote(values: np.ndarray, weights: np.ndarray, threshold: float = 0.15) -> int:
    """
    Convert weighted mean back to {-1, 0, 1} with a mild neutral band.
    """
    score = weighted_mean(values, weights)
    if score >= threshold:
        return 1
    if score <= -threshold:
        return -1
    return 0


def build_doc_weighted_fields(doc_df: pd.DataFrame, anchor_date: pd.Timestamp) -> pd.DataFrame:
    x = doc_df.copy()

    x["effective_date"] = pd.to_datetime(x["effective_date"])
    x["anchor_date"] = anchor_date
    x["days_ago"] = (anchor_date - x["effective_date"]).dt.days

    x["recency_weight"] = x["days_ago"].apply(recency_weight)

    if "materiality_score" not in x.columns:
        x["materiality_score"] = 0.0
    x["materiality_score"] = x["materiality_score"].fillna(0.0).astype(float)

    # small floor so that non-zero docs still count even if materiality is low
    x["doc_weight"] = x["recency_weight"] * (0.25 + 0.75 * x["materiality_score"])
    return x


def aggregate_one_stock_one_date(
    stock_id: str,
    anchor_date: pd.Timestamp,
    doc_df: pd.DataFrame,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> Dict[str, Any]:
    if len(doc_df) == 0:
        row = {
            "date": anchor_date,
            "stock_id": stock_id,
            "lookback_days": lookback_days,
            "n_docs_in_window": 0,
            "n_report_docs_in_window": 0,
            "n_event_docs_in_window": 0,
            "n_governance_docs_in_window": 0,
            "window_start": anchor_date - pd.Timedelta(days=lookback_days - 1),
            "window_end": anchor_date,
            "doc_titles_top": [],
            "doc_types_in_window": [],
            "doc_groups_in_window": [],
            "summary_concat": "",
            "top_evidence": [],
            "avg_materiality_score": 0.0,
            "max_materiality_score": 0.0,
            "avg_confidence": 0.0,
        }
        for c in FACTOR_COLUMNS:
            row[f"{c}_score"] = 0.0
            row[f"{c}_agg"] = 0
        return row

    x = build_doc_weighted_fields(doc_df, anchor_date=anchor_date)

    weights = x["doc_weight"].to_numpy(dtype=float)

    row: Dict[str, Any] = {
        "date": anchor_date,
        "stock_id": stock_id,
        "lookback_days": lookback_days,
        "window_start": anchor_date - pd.Timedelta(days=lookback_days - 1),
        "window_end": anchor_date,
        "n_docs_in_window": int(len(x)),
        "n_report_docs_in_window": int((x["doc_group"] == "report").sum()),
        "n_event_docs_in_window": int((x["doc_group"] == "event").sum()),
        "n_governance_docs_in_window": int((x["doc_group"] == "governance").sum()),
        "doc_titles_top": x.sort_values("doc_weight", ascending=False)["title"].head(8).tolist(),
        "doc_types_in_window": sorted(set(x["doc_type"].astype(str).tolist())),
        "doc_groups_in_window": sorted(set(x["doc_group"].astype(str).tolist())),
        "avg_materiality_score": float(x["materiality_score"].mean()),
        "max_materiality_score": float(x["materiality_score"].max()),
        "avg_confidence": float(x["confidence"].fillna(0.0).astype(float).mean()) if "confidence" in x.columns else 0.0,
    }

    # concatenate top summaries only, ordered by weight
    top_summary_df = x.sort_values(["doc_weight", "effective_date"], ascending=[False, False]).head(6)
    summaries = [
        normalize_text(s)
        for s in top_summary_df["summary"].tolist()
        if normalize_text(s)
    ]
    row["summary_concat"] = " || ".join(summaries)

    # collect top evidence
    evidence_items: List[str] = []
    if "key_evidence" in x.columns:
        for _, r in top_summary_df.iterrows():
            for ev in _ensure_list(r["key_evidence"]):
                ev = normalize_text(ev)
                if ev:
                    evidence_items.append(ev)
    # dedup preserve order
    seen = set()
    dedup_evidence = []
    for ev in evidence_items:
        if ev not in seen:
            seen.add(ev)
            dedup_evidence.append(ev)
    row["top_evidence"] = dedup_evidence[:10]

    # factor aggregation
    for c in FACTOR_COLUMNS:
        vals = x[c].fillna(0).astype(float).to_numpy(dtype=float)
        score = weighted_mean(vals, weights)
        agg = weighted_vote(vals, weights, threshold=0.15)
        row[f"{c}_score"] = score
        row[f"{c}_agg"] = agg

    return row


def build_stock_day_text_summary(
    document_features_df: pd.DataFrame,
    registry_anchor_df: pd.DataFrame,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
) -> pd.DataFrame:
    document_features_df = document_features_df.copy()
    registry_anchor_df = registry_anchor_df.copy()

    document_features_df["effective_date"] = pd.to_datetime(document_features_df["effective_date"])
    registry_anchor_df["date"] = pd.to_datetime(registry_anchor_df["date"])

    out_rows: List[Dict[str, Any]] = []

    # evaluation surface = stocks that appear on selected anchor dates
    for anchor_date, date_slice in registry_anchor_df.groupby("date"):
        window_start = anchor_date - pd.Timedelta(days=lookback_days - 1)

        # docs in the rolling window for this anchor date
        docs_in_window = document_features_df[
            (document_features_df["effective_date"] >= window_start)
            & (document_features_df["effective_date"] <= anchor_date)
        ].copy()

        # only rank stocks that exist on this anchor-date evaluation surface
        stocks_today = sorted(date_slice["stock_id"].astype(str).unique().tolist())

        for stock_id in stocks_today:
            stock_docs = docs_in_window[docs_in_window["stock_id"].astype(str) == stock_id].copy()
            row = aggregate_one_stock_one_date(
                stock_id=stock_id,
                anchor_date=anchor_date,
                doc_df=stock_docs,
                lookback_days=lookback_days,
            )

            # carry forward a few anchor-date surface stats from registry row if available
            reg_row = date_slice[date_slice["stock_id"].astype(str) == stock_id].iloc[0]
            row["anchor_surface_n_docs_total"] = int(reg_row["n_docs_total"]) if "n_docs_total" in reg_row else None
            row["anchor_surface_n_report_docs"] = int(reg_row["n_report_docs"]) if "n_report_docs" in reg_row else None
            row["anchor_surface_n_event_docs"] = int(reg_row["n_event_docs"]) if "n_event_docs" in reg_row else None
            row["anchor_surface_n_governance_docs"] = int(reg_row["n_governance_docs"]) if "n_governance_docs" in reg_row else None

            out_rows.append(row)

    out_df = pd.DataFrame(out_rows)
    out_df = out_df.sort_values(["date", "stock_id"]).reset_index(drop=True)
    return out_df


def summarize_output(df: pd.DataFrame) -> None:
    print("rows:", len(df))
    print("stocks:", df["stock_id"].nunique())
    print("dates:", df["date"].nunique())
    print("avg n_docs_in_window:", round(df["n_docs_in_window"].mean(), 3))
    print("avg report docs:", round(df["n_report_docs_in_window"].mean(), 3))
    print("avg event docs:", round(df["n_event_docs_in_window"].mean(), 3))
    print("avg governance docs:", round(df["n_governance_docs_in_window"].mean(), 3))


def main():
    parser = argparse.ArgumentParser(description="Build stock-day rolling text summary for Mode A time subset.")
    parser.add_argument(
        "--document-features-path",
        type=str,
        default="data/stage2/mode_a_time_subset/document_features_time_subset.parquet",
    )
    parser.add_argument(
        "--registry-anchor-path",
        type=str,
        default="data/stage2/mode_a_time_subset/stock_day_doc_registry_time_subset.parquet",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="data/stage2/mode_a_time_subset/stock_day_text_summary_time_subset.parquet",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=60,
    )

    args = parser.parse_args()

    document_features_df = pd.read_parquet(args.document_features_path)
    registry_anchor_df = pd.read_parquet(args.registry_anchor_path)

    out_df = build_stock_day_text_summary(
        document_features_df=document_features_df,
        registry_anchor_df=registry_anchor_df,
        lookback_days=args.lookback_days,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(output_path, index=False)

    summarize_output(out_df)
    print("saved:", output_path)


if __name__ == "__main__":
    main()