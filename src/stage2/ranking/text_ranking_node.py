from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_TOP_K = 10


def load_text_factor_panel(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["stock_id"] = df["stock_id"].astype(str)
    return df


def ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "text_total_score_raw" not in out.columns:
        raise ValueError("text_factor_panel must contain 'text_total_score_raw'.")

    out["text_total_score_raw"] = out["text_total_score_raw"].fillna(0.0).astype(float)

    if "avg_confidence" not in out.columns:
        out["avg_confidence"] = 0.0
    out["avg_confidence"] = out["avg_confidence"].fillna(0.0).astype(float)

    if "avg_materiality_score" not in out.columns:
        out["avg_materiality_score"] = 0.0
    out["avg_materiality_score"] = out["avg_materiality_score"].fillna(0.0).astype(float)

    return out


def zscore_within_date(x: pd.Series) -> pd.Series:
    mu = x.mean()
    sd = x.std(ddof=0)
    if sd == 0 or pd.isna(sd):
        return pd.Series(np.zeros(len(x)), index=x.index)
    return (x - mu) / sd


def build_text_rank_panel(
    factor_df: pd.DataFrame,
    top_k: int = DEFAULT_TOP_K,
) -> pd.DataFrame:
    out = ensure_columns(factor_df)

    # For now ranking score = raw factor-layer total score.
    # Keep a separate final score field so later we can extend calibration without touching factor panel.
    out["text_score"] = out["text_total_score_raw"]

    out["text_score_z"] = out.groupby("date")["text_score"].transform(zscore_within_date)

    out["text_rank"] = (
        out.groupby("date")["text_score"]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    out["is_top_k"] = (out["text_rank"] <= int(top_k)).astype(int)

    # Stage1-style convenience aliases for downstream evaluation
    out["score"] = out["text_score"]
    out["rank"] = out["text_rank"]

    rank_front_cols = [
        "date",
        "stock_id",
        "score",
        "rank",
        "text_score",
        "text_score_z",
        "text_rank",
        "is_top_k",
    ]

    keep_rest = [c for c in out.columns if c not in rank_front_cols]
    out = out[rank_front_cols + keep_rest].sort_values(["date", "text_rank", "stock_id"]).reset_index(drop=True)

    return out


def summarize_output(df: pd.DataFrame, top_k: int) -> None:
    print("rows:", len(df))
    print("stocks:", df["stock_id"].nunique())
    print("dates:", df["date"].nunique())
    print("avg text_score:", round(df["text_score"].mean(), 4))
    print(f"top-{top_k} picks total:", int(df["is_top_k"].sum()))

    by_date = (
        df.groupby("date")
        .agg(
            n_stocks=("stock_id", "nunique"),
            avg_score=("text_score", "mean"),
            n_top_k=("is_top_k", "sum"),
        )
        .reset_index()
    )
    print("\nby date:")
    print(by_date.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Build text ranking panel from text factor panel.")
    parser.add_argument(
        "--factor-panel-path",
        type=str,
        default="data/stage2/mode_a_time_subset/text_factor_panel_time_subset.parquet",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="data/stage2/mode_a_time_subset/text_rank_panel_time_subset.parquet",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )
    args = parser.parse_args()

    factor_df = load_text_factor_panel(args.factor_panel_path)
    rank_df = build_text_rank_panel(factor_df, top_k=args.top_k)

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rank_df.to_parquet(output_path, index=False)

    summarize_output(rank_df, top_k=args.top_k)
    print("saved:", output_path)


if __name__ == "__main__":
    main()