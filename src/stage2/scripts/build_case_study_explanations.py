# src/stage2/scripts/build_case_study_explanations.py
#
# Purpose
# -------
# Attach Stage2 explanations to case-study candidates by merging:
#   1) case_study_candidates.csv
#   2) stock_day_text_summary_time_subset.parquet
#   3) text_factor_panel_time_subset.parquet
#   4) text_rank_panel_time_subset_4dates.parquet (or full rank panel)
#   5) document_features_time_subset.parquet
#
# Outputs
# -------
# 1) enriched_case_studies.csv
#    One row per candidate (date, stock_id), with Stage2 summary/evidence/drivers.
#
# 2) enriched_case_studies.json
#    Rich presentation-friendly JSON, including top supporting documents.
#
# 3) top_supporting_documents.csv
#    Flattened document-level evidence table for easy manual review.
#
# Example
# -------
# python -m src.stage2.scripts.build_case_study_explanations \
#   --case-study-path data/stage2/mode_a_time_subset/evaluation_text_vs_stage1_signals/case_study_candidates.csv \
#   --summary-path data/stage2/mode_a_time_subset/stock_day_text_summary_time_subset.parquet \
#   --factor-path data/stage2/mode_a_time_subset/text_factor_panel_time_subset.parquet \
#   --rank-path data/stage2/mode_a_time_subset/text_rank_panel_time_subset_4dates.parquet \
#   --document-features-path data/stage2/mode_a_time_subset/document_features_time_subset.parquet \
#   --output-dir data/stage2/mode_a_time_subset/case_study_explanations_signals

# python -m src.stage2.scripts.build_case_study_explanations \
#   --case-study-path data/stage2/mode_a_time_subset/evaluation_text_vs_stage1_signals_fund/case_study_candidates.csv \
#   --summary-path data/stage2/mode_a_time_subset/stock_day_text_summary_time_subset.parquet \
#   --factor-path data/stage2/mode_a_time_subset/text_factor_panel_time_subset.parquet \
#   --rank-path data/stage2/mode_a_time_subset/text_rank_panel_time_subset_4dates.parquet \
#   --document-features-path data/stage2/mode_a_time_subset/document_features_time_subset.parquet \
#   --output-dir data/stage2/mode_a_time_subset/case_study_explanations_signals_fund

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


FACTOR_COLS = [
    "earnings_signal",
    "growth_signal",
    "profitability_signal",
    "risk_signal",
    "financing_signal",
    "innovation_signal",
    "shareholder_alignment_signal",
    "governance_quality_signal",
]

SUMMARY_CANDIDATE_COLS = [
    "date",
    "stock_id",
    "n_docs_in_window",
    "n_report_docs_in_window",
    "n_event_docs_in_window",
    "n_governance_docs_in_window",
    "avg_materiality_score",
    "avg_confidence",
    "summary_concat",
    "top_evidence",
    "doc_titles_top",
]

FACTOR_PANEL_CANDIDATE_COLS = [
    "date",
    "stock_id",
    "text_factor_core_score",
    "text_total_score_raw",
    "dominant_positive_driver",
    "dominant_negative_driver",
]

RANK_PANEL_CANDIDATE_COLS = [
    "date",
    "stock_id",
    "text_score",
    "score",
    "rank",
    "is_top_k",
]

DOC_FEATURE_BASE_COLS = [
    "announcement_id",
    "stock_id",
    "effective_date",
    "doc_type",
    "doc_group",
    "title",
    "materiality_score",
    "confidence",
    "summary",
    "key_evidence",
    "reasoning",
    "event_type",
    "primary_topic",
    "sentiment",
]

DOC_FEATURE_EXTRA_COLS = FACTOR_COLS + [
    "emerging_signal_1_name",
    "emerging_signal_1_value",
    "emerging_signal_2_name",
    "emerging_signal_2_value",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Attach Stage2 explanations to case-study candidates.")
    parser.add_argument("--case-study-path", required=True, type=str)
    parser.add_argument("--summary-path", required=True, type=str)
    parser.add_argument("--factor-path", required=True, type=str)
    parser.add_argument("--rank-path", required=True, type=str)
    parser.add_argument("--document-features-path", required=True, type=str)
    parser.add_argument("--output-dir", required=True, type=str)
    parser.add_argument("--lookback-days", type=int, default=60)
    parser.add_argument("--max-docs-per-case", type=int, default=5)
    parser.add_argument("--min-materiality", type=float, default=0.0)
    return parser.parse_args()


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def normalize_date_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    out = df.copy()
    out[col] = pd.to_datetime(out[col]).dt.normalize()
    return out


def safe_literal_eval(x: Any) -> Any:
    if isinstance(x, (list, dict)):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return None
        try:
            return ast.literal_eval(s)
        except Exception:
            return x
    return x


def to_jsonable(x: Any) -> Any:
    if x is None:
        return None

    # pandas / numpy timestamps
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(x).strftime("%Y-%m-%d")

    # numpy scalars
    if isinstance(x, np.generic):
        x = x.item()

    # basic python scalars
    if isinstance(x, (str, int, float, bool)):
        if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
            return None
        return x

    # list / tuple / set
    if isinstance(x, (list, tuple, set)):
        return [to_jsonable(v) for v in x]

    # numpy arrays
    if isinstance(x, np.ndarray):
        return [to_jsonable(v) for v in x.tolist()]

    # dict
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}

    # pandas NA-like scalar only
    try:
        if pd.isna(x):
            return None
    except Exception:
        pass

    return str(x)


def load_case_studies(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "date" not in df.columns or "stock_id" not in df.columns:
        raise ValueError("case study csv must contain date and stock_id")
    df = normalize_date_col(df, "date")
    return df


def select_existing(df: pd.DataFrame, cols: Iterable[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


def build_doc_weight(df: pd.DataFrame, anchor_date: pd.Timestamp, lookback_days: int) -> pd.DataFrame:
    out = df.copy()
    out["days_ago"] = (anchor_date - out["effective_date"]).dt.days
    out = out[(out["days_ago"] >= 0) & (out["days_ago"] <= lookback_days - 1)].copy()

    # recency: newer docs get larger weight
    out["recency_weight"] = 1.0 - (out["days_ago"] / max(lookback_days - 1, 1))
    out["recency_weight"] = out["recency_weight"].clip(lower=0.05)

    # materiality / confidence
    if "materiality_score" not in out.columns:
        out["materiality_score"] = 0.5
    if "confidence" not in out.columns:
        out["confidence"] = 0.7

    out["materiality_score"] = pd.to_numeric(out["materiality_score"], errors="coerce").fillna(0.5)
    out["confidence"] = pd.to_numeric(out["confidence"], errors="coerce").fillna(0.7)

    out["doc_weight"] = (
        out["recency_weight"]
        * (0.5 + out["materiality_score"].clip(lower=0.0, upper=1.0))
        * (0.5 + 0.5 * out["confidence"].clip(lower=0.0, upper=1.0))
    )
    return out


def best_factor_snapshot(doc_df: pd.DataFrame) -> dict[str, float]:
    if doc_df.empty:
        return {c: 0.0 for c in FACTOR_COLS}

    weighted = {}
    w = doc_df["doc_weight"].fillna(1.0).astype(float)
    w_sum = w.sum()
    for c in FACTOR_COLS:
        if c not in doc_df.columns:
            weighted[c] = 0.0
            continue
        s = pd.to_numeric(doc_df[c], errors="coerce").fillna(0.0).astype(float)
        weighted[c] = float(np.dot(s, w) / w_sum) if w_sum > 0 else float(s.mean())
    return weighted


def top_supporting_docs(
    case_docs: pd.DataFrame,
    max_docs: int,
    min_materiality: float,
) -> pd.DataFrame:
    if case_docs.empty:
        return case_docs.copy()

    df = case_docs.copy()
    df["materiality_score"] = pd.to_numeric(df["materiality_score"], errors="coerce").fillna(0.0)
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)
    df["doc_weight"] = pd.to_numeric(df["doc_weight"], errors="coerce").fillna(0.0)

    df = df[df["materiality_score"] >= min_materiality].copy()

    # rank by doc_weight first, then materiality, then confidence
    df = df.sort_values(
        ["doc_weight", "materiality_score", "confidence", "effective_date"],
        ascending=[False, False, False, False],
    )

    keep_cols = select_existing(df, DOC_FEATURE_BASE_COLS + DOC_FEATURE_EXTRA_COLS + ["doc_weight", "days_ago"])
    return df[keep_cols].head(max_docs).copy()


def flatten_for_csv(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    try:
        return json.dumps(to_jsonable(x), ensure_ascii=False)
    except Exception:
        return str(x)


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)

    case_df = load_case_studies(args.case_study_path)
    summary_df = normalize_date_col(pd.read_parquet(args.summary_path), "date")
    factor_df = normalize_date_col(pd.read_parquet(args.factor_path), "date")
    rank_df = normalize_date_col(pd.read_parquet(args.rank_path), "date")
    doc_df = normalize_date_col(pd.read_parquet(args.document_features_path), "effective_date")

    summary_keep = select_existing(summary_df, SUMMARY_CANDIDATE_COLS)
    factor_keep = select_existing(factor_df, FACTOR_PANEL_CANDIDATE_COLS)
    rank_keep = select_existing(rank_df, RANK_PANEL_CANDIDATE_COLS)
    doc_keep = select_existing(doc_df, DOC_FEATURE_BASE_COLS + DOC_FEATURE_EXTRA_COLS)

    summary_small = summary_df[summary_keep].copy()
    factor_small = factor_df[factor_keep].copy()
    rank_small = rank_df[rank_keep].copy()
    doc_small = doc_df[doc_keep].copy()

    # attach stock-day summary / factor / rank
    enriched = case_df.merge(summary_small, on=["date", "stock_id"], how="left")
    enriched = enriched.merge(factor_small, on=["date", "stock_id"], how="left", suffixes=("", "_factor"))
    enriched = enriched.merge(rank_small, on=["date", "stock_id"], how="left", suffixes=("", "_rank"))

    # build document-level support
    enriched_records: list[dict[str, Any]] = []
    support_rows: list[pd.DataFrame] = []

    for _, row in enriched.iterrows():
        anchor_date = pd.Timestamp(row["date"]).normalize()
        stock_id = str(row["stock_id"])

        case_docs = doc_small[doc_small["stock_id"].astype(str) == stock_id].copy()
        case_docs = build_doc_weight(case_docs, anchor_date, args.lookback_days)

        if not case_docs.empty:
            case_docs["case_date"] = anchor_date
            case_docs["case_stock_id"] = stock_id

        best_docs = top_supporting_docs(
            case_docs=case_docs,
            max_docs=args.max_docs_per_case,
            min_materiality=args.min_materiality,
        )

        if not best_docs.empty:
            support_rows.append(best_docs)

        factor_snapshot = best_factor_snapshot(case_docs)

        record = row.to_dict()
        record["stage2_weighted_factor_snapshot"] = factor_snapshot
        record["top_supporting_docs"] = []

        if not best_docs.empty:
            docs_payload = []
            for _, d in best_docs.iterrows():
                doc_item = {}
                for c in best_docs.columns:
                    doc_item[c] = to_jsonable(d[c])
                docs_payload.append(doc_item)
            record["top_supporting_docs"] = docs_payload

        # convenience strings for slides
        record["slide_support_doc_titles"] = " | ".join(
            [str(x.get("title", "")) for x in record["top_supporting_docs"][:3]]
        )
        record["slide_support_doc_types"] = " | ".join(
            [str(x.get("doc_type", "")) for x in record["top_supporting_docs"][:3]]
        )
        record["slide_support_doc_summaries"] = " || ".join(
            [str(x.get("summary", "")) for x in record["top_supporting_docs"][:3]]
        )
        record["slide_support_key_evidence"] = " || ".join(
            [str(x.get("key_evidence", "")) for x in record["top_supporting_docs"][:3]]
        )

        enriched_records.append(record)

    enriched_df = pd.DataFrame(enriched_records)

    # flatten some object columns for csv
    csv_df = enriched_df.copy()
    for c in csv_df.columns:
        if csv_df[c].dtype == "object":
            csv_df[c] = csv_df[c].apply(flatten_for_csv)

    csv_path = output_dir / "enriched_case_studies.csv"
    json_path = output_dir / "enriched_case_studies.json"
    support_csv_path = output_dir / "top_supporting_documents.csv"

    csv_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    with json_path.open("w", encoding="utf-8") as f:
        json.dump([to_jsonable(r) for r in enriched_records], f, ensure_ascii=False, indent=2)

    if support_rows:
        support_df = pd.concat(support_rows, axis=0, ignore_index=True)
        support_df.to_csv(support_csv_path, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame().to_csv(support_csv_path, index=False, encoding="utf-8-sig")

    print(f"saved: {csv_path}")
    print(f"saved: {json_path}")
    print(f"saved: {support_csv_path}")
    print(f"rows: {len(enriched_df)}")
    print(f"unique stocks: {enriched_df['stock_id'].nunique() if 'stock_id' in enriched_df.columns else 0}")
    print(f"unique dates: {enriched_df['date'].nunique() if 'date' in enriched_df.columns else 0}")


if __name__ == "__main__":
    main()

# import pandas as pd

# pd.set_option('display.max_columns', None)
# pd.set_option('display.width', 2000)

# df = pd.read_csv("data/stage2/mode_a_time_subset/case_study_explanations_signals/enriched_case_studies.csv")
# print(df.columns.tolist())
# print(df.head(5))

# docs = pd.read_csv("data/stage2/mode_a_time_subset/case_study_explanations_signals/top_supporting_documents.csv")
# print(docs.columns.tolist())
# print(docs.head(10))