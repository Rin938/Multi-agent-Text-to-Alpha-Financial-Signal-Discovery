from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


DEFAULT_TOP_K = 10


# ============================================================
# Loading / standardization
# ============================================================

def load_text_rank_panel(path: str | Path) -> pd.DataFrame:
    """
    Expected text rank panel columns:
    - date
    - stock_id
    - score
    - rank

    Plus optional interpretation columns:
    - text_score
    - text_score_z
    - is_top_k
    - dominant_positive_driver
    - dominant_negative_driver
    - summary_concat
    - top_evidence
    """
    df = pd.read_parquet(path).copy()

    df["date"] = pd.to_datetime(df["date"])
    df["stock_id"] = df["stock_id"].astype(str)

    required = {"date", "stock_id", "score", "rank"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Text rank panel missing required columns: {missing}")

    df["score"] = df["score"].astype(float)
    df["rank"] = df["rank"].astype(float)

    return df


def load_stage1_ranking(path: str | Path) -> pd.DataFrame:
    """
    Expected Stage1 ranking columns should include at least:
    - date
    - stock_id
    - score
    - rank

    If the real Stage1 file uses slightly different names, normalize them here.
    """
    path = Path(path)

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path).copy()
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path).copy()
    else:
        raise ValueError("stage1 ranking path must be parquet or csv")

    rename_map = {}

    if "rank_score" in df.columns and "score" not in df.columns:
        rename_map["rank_score"] = "score"
    if "ranking_score" in df.columns and "score" not in df.columns:
        rename_map["ranking_score"] = "score"
    if "ranking_rank" in df.columns and "rank" not in df.columns:
        rename_map["ranking_rank"] = "rank"
    if "stage1_score" in df.columns and "score" not in df.columns:
        rename_map["stage1_score"] = "score"
    if "stage1_rank" in df.columns and "rank" not in df.columns:
        rename_map["stage1_rank"] = "rank"

    if rename_map:
        df = df.rename(columns=rename_map)

    required = {"date", "stock_id", "score", "rank"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Stage1 ranking missing required columns: {missing}")

    df["date"] = pd.to_datetime(df["date"])
    df["stock_id"] = df["stock_id"].astype(str)
    df["score"] = df["score"].astype(float)
    df["rank"] = df["rank"].astype(float)

    return df[["date", "stock_id", "score", "rank"]].copy()


# ============================================================
# Merge / comparison
# ============================================================

def merge_text_vs_stage1(
    text_rank_df: pd.DataFrame,
    stage1_df: pd.DataFrame,
) -> pd.DataFrame:
    keep_text_cols = [
        "date",
        "stock_id",
        "score",
        "rank",
        "text_score",
        "text_score_z",
        "text_rank",
        "is_top_k",
        "dominant_positive_driver",
        "dominant_negative_driver",
        "summary_concat",
        "top_evidence",
    ]
    keep_text_cols = [c for c in keep_text_cols if c in text_rank_df.columns]

    t = text_rank_df[keep_text_cols].copy().rename(
        columns={
            "score": "text_score_main",
            "rank": "text_rank_main",
        }
    )

    # normalize aliases if only score/rank exist
    if "text_score" not in t.columns and "text_score_main" in t.columns:
        t["text_score"] = t["text_score_main"]
    if "text_rank" not in t.columns and "text_rank_main" in t.columns:
        t["text_rank"] = t["text_rank_main"]

    s = stage1_df.rename(
        columns={
            "score": "stage1_score",
            "rank": "stage1_rank",
        }
    ).copy()

    merged = t.merge(
        s,
        on=["date", "stock_id"],
        how="inner",
        validate="one_to_one",
    )

    merged["rank_gap"] = merged["text_rank"] - merged["stage1_rank"]
    merged["abs_rank_gap"] = merged["rank_gap"].abs()

    return merged.sort_values(["date", "text_rank", "stock_id"]).reset_index(drop=True)


# ============================================================
# Metrics
# ============================================================

def safe_corr(a: pd.Series, b: pd.Series, method: str) -> float:
    if len(a) < 2:
        return np.nan
    try:
        return float(a.corr(b, method=method))
    except Exception:
        return np.nan


def date_level_rank_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for dt, g in df.groupby("date"):
        rows.append(
            {
                "date": dt,
                "n_names": int(len(g)),
                "pearson_score_corr": safe_corr(g["text_score"], g["stage1_score"], method="pearson"),
                "spearman_rank_corr": safe_corr(g["text_rank"], g["stage1_rank"], method="spearman"),
                "avg_abs_rank_gap": float(g["abs_rank_gap"].mean()) if len(g) > 0 else np.nan,
                "median_abs_rank_gap": float(g["abs_rank_gap"].median()) if len(g) > 0 else np.nan,
            }
        )

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def top_k_overlap_stats(
    df: pd.DataFrame,
    top_k: int = DEFAULT_TOP_K,
) -> pd.DataFrame:
    rows = []

    for dt, g in df.groupby("date"):
        text_top = set(g.loc[g["text_rank"] <= top_k, "stock_id"].astype(str))
        stage1_top = set(g.loc[g["stage1_rank"] <= top_k, "stock_id"].astype(str))

        inter = text_top & stage1_top
        union = text_top | stage1_top

        rows.append(
            {
                "date": dt,
                "n_names": int(len(g)),
                "top_k": int(top_k),
                "text_top_k_size": int(len(text_top)),
                "stage1_top_k_size": int(len(stage1_top)),
                "top_k_overlap_count": int(len(inter)),
                "top_k_overlap_ratio_text_base": float(len(inter) / len(text_top)) if len(text_top) > 0 else np.nan,
                "top_k_overlap_ratio_stage1_base": float(len(inter) / len(stage1_top)) if len(stage1_top) > 0 else np.nan,
                "top_k_jaccard": float(len(inter) / len(union)) if len(union) > 0 else np.nan,
                "text_only_names": sorted(text_top - stage1_top),
                "stage1_only_names": sorted(stage1_top - text_top),
                "shared_names": sorted(inter),
            }
        )

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


# ============================================================
# Case study candidates
# ============================================================

def build_case_study_candidates(
    merged_df: pd.DataFrame,
    top_k: int = DEFAULT_TOP_K,
    per_date_limit: int = 5,
) -> pd.DataFrame:
    """
    Find names with large disagreement between text ranking and Stage1 ranking.
    Focus on:
    - text top K but not Stage1 top K
    - Stage1 top K but not text top K
    """
    rows: List[pd.DataFrame] = []

    for dt, g in merged_df.groupby("date"):
        g = g.copy()

        g["text_top_k_flag"] = (g["text_rank"] <= top_k).astype(int)
        g["stage1_top_k_flag"] = (g["stage1_rank"] <= top_k).astype(int)

        text_over_stage1 = g[
            (g["text_top_k_flag"] == 1) & (g["stage1_top_k_flag"] == 0)
        ].sort_values(["abs_rank_gap", "text_rank"], ascending=[False, True]).head(per_date_limit)

        if len(text_over_stage1) > 0:
            tmp = text_over_stage1.copy()
            tmp["case_type"] = "text_prefers"
            rows.append(tmp)

        stage1_over_text = g[
            (g["text_top_k_flag"] == 0) & (g["stage1_top_k_flag"] == 1)
        ].sort_values(["abs_rank_gap", "stage1_rank"], ascending=[False, True]).head(per_date_limit)

        if len(stage1_over_text) > 0:
            tmp = stage1_over_text.copy()
            tmp["case_type"] = "stage1_prefers"
            rows.append(tmp)

    if not rows:
        return pd.DataFrame()

    out = pd.concat(rows, axis=0, ignore_index=True)

    keep_cols = [
        "date",
        "stock_id",
        "case_type",
        "text_score",
        "text_score_z",
        "text_rank",
        "stage1_score",
        "stage1_rank",
        "rank_gap",
        "abs_rank_gap",
        "dominant_positive_driver",
        "dominant_negative_driver",
        "summary_concat",
        "top_evidence",
    ]
    keep_cols = [c for c in keep_cols if c in out.columns]

    out = out[keep_cols].sort_values(
        ["date", "case_type", "abs_rank_gap"],
        ascending=[True, True, False],
    ).reset_index(drop=True)

    return out


# ============================================================
# Main evaluation routine
# ============================================================

def evaluate_text_vs_stage1(
    text_rank_panel_path: str | Path,
    stage1_ranking_path: str | Path,
    output_dir: str | Path,
    top_k: int = DEFAULT_TOP_K,
) -> Dict[str, pd.DataFrame]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    text_rank_df = load_text_rank_panel(text_rank_panel_path)
    stage1_df = load_stage1_ranking(stage1_ranking_path)

    merged_df = merge_text_vs_stage1(text_rank_df, stage1_df)

    rank_metrics_df = date_level_rank_metrics(merged_df)
    overlap_df = top_k_overlap_stats(merged_df, top_k=top_k)
    case_df = build_case_study_candidates(merged_df, top_k=top_k, per_date_limit=5)

    # save outputs
    merged_df.to_parquet(output_dir / "text_vs_stage1_merged.parquet", index=False)
    rank_metrics_df.to_csv(output_dir / "date_level_rank_metrics.csv", index=False, encoding="utf-8-sig")
    overlap_df.to_csv(output_dir / "top_k_overlap_by_date.csv", index=False, encoding="utf-8-sig")

    if len(case_df) > 0:
        case_df.to_csv(output_dir / "case_study_candidates.csv", index=False, encoding="utf-8-sig")

    overall_summary = pd.DataFrame(
        [
            {
                "n_rows_merged": int(len(merged_df)),
                "n_dates": int(merged_df["date"].nunique()),
                "n_stocks": int(merged_df["stock_id"].nunique()),
                "avg_pearson_score_corr": float(rank_metrics_df["pearson_score_corr"].mean()) if len(rank_metrics_df) > 0 else np.nan,
                "avg_spearman_rank_corr": float(rank_metrics_df["spearman_rank_corr"].mean()) if len(rank_metrics_df) > 0 else np.nan,
                "avg_abs_rank_gap": float(rank_metrics_df["avg_abs_rank_gap"].mean()) if len(rank_metrics_df) > 0 else np.nan,
                "avg_top_k_overlap_count": float(overlap_df["top_k_overlap_count"].mean()) if len(overlap_df) > 0 else np.nan,
                "avg_top_k_jaccard": float(overlap_df["top_k_jaccard"].mean()) if len(overlap_df) > 0 else np.nan,
            }
        ]
    )
    overall_summary.to_csv(output_dir / "overall_summary.csv", index=False, encoding="utf-8-sig")

    print("saved:", output_dir / "text_vs_stage1_merged.parquet")
    print("saved:", output_dir / "date_level_rank_metrics.csv")
    print("saved:", output_dir / "top_k_overlap_by_date.csv")
    if len(case_df) > 0:
        print("saved:", output_dir / "case_study_candidates.csv")
    print("saved:", output_dir / "overall_summary.csv")

    print("\n=== overall summary ===")
    print(overall_summary.to_string(index=False))

    print("\n=== date-level rank metrics ===")
    print(rank_metrics_df.to_string(index=False))

    print("\n=== top-k overlap by date ===")
    print(
        overlap_df[
            ["date", "n_names", "top_k", "top_k_overlap_count", "top_k_jaccard"]
        ].to_string(index=False)
    )

    return {
        "merged_df": merged_df,
        "rank_metrics_df": rank_metrics_df,
        "overlap_df": overlap_df,
        "case_df": case_df,
        "overall_summary": overall_summary,
    }


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Compare Stage2 text ranking vs Stage1 ranking.")
    parser.add_argument(
        "--text-rank-panel-path",
        type=str,
        default="data/stage2/mode_a_time_subset/text_rank_panel_time_subset.parquet",
    )
    parser.add_argument(
        "--stage1-ranking-path",
        type=str,
        required=True,
        help="Path to Stage1 ranking output (parquet/csv) with columns: date, stock_id, score, rank",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/stage2/mode_a_time_subset/evaluation_text_vs_stage1",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )

    args = parser.parse_args()

    evaluate_text_vs_stage1(
        text_rank_panel_path=args.text_rank_panel_path,
        stage1_ranking_path=args.stage1_ranking_path,
        output_dir=args.output_dir,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()