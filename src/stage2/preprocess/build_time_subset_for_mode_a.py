from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd


LOOKBACK_DAYS = 60
DEFAULT_N_HIGH_COVERAGE = 2
DEFAULT_N_HIGH_REPORT = 2
DEFAULT_N_COMPLEX = 1


def load_inputs(
    registry_path: str | Path,
    document_master_path: str | Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    registry_df = pd.read_parquet(registry_path).copy()
    document_master_df = pd.read_parquet(document_master_path).copy()

    registry_df["date"] = pd.to_datetime(registry_df["date"])
    document_master_df["effective_date"] = pd.to_datetime(document_master_df["effective_date"])

    return registry_df, document_master_df


def build_date_summary(registry_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build date-level summary from stock_day_doc_registry.
    One row per date.
    """
    date_summary = (
        registry_df.groupby("date")
        .agg(
            n_stocks_on_date=("stock_id", "nunique"),
            n_stock_day_rows=("stock_id", "size"),
            n_docs_on_date=("n_docs_total", "sum"),
            n_report_docs_on_date=("n_report_docs", "sum"),
            n_event_docs_on_date=("n_event_docs", "sum"),
            n_governance_docs_on_date=("n_governance_docs", "sum"),
            avg_docs_per_stock_on_date=("n_docs_total", "mean"),
            max_docs_for_any_stock_on_date=("n_docs_total", "max"),
            n_low_text_rows_on_date=("has_low_text_doc", "sum"),
        )
        .reset_index()
        .sort_values("date")
        .reset_index(drop=True)
    )
    return date_summary


def pick_anchor_dates(
    date_summary: pd.DataFrame,
    n_high_coverage: int = DEFAULT_N_HIGH_COVERAGE,
    n_high_report: int = DEFAULT_N_HIGH_REPORT,
    n_complex: int = DEFAULT_N_COMPLEX,
) -> pd.DataFrame:
    """
    Select anchor dates using simple deterministic ranking rules.
    Deduplicate dates across buckets.
    """

    # bucket 1: high coverage
    bucket_coverage = date_summary.sort_values(
        ["n_stocks_on_date", "n_docs_on_date", "date"],
        ascending=[False, False, True],
    ).head(n_high_coverage).copy()
    bucket_coverage["selection_bucket"] = "high_coverage"

    # bucket 2: high report density
    bucket_report = date_summary.sort_values(
        ["n_report_docs_on_date", "n_stocks_on_date", "date"],
        ascending=[False, False, True],
    ).head(n_high_report).copy()
    bucket_report["selection_bucket"] = "high_report"

    # bucket 3: high complexity
    bucket_complex = date_summary.sort_values(
        ["avg_docs_per_stock_on_date", "max_docs_for_any_stock_on_date", "date"],
        ascending=[False, False, True],
    ).head(n_complex).copy()
    bucket_complex["selection_bucket"] = "high_complexity"

    selected = pd.concat(
        [bucket_coverage, bucket_report, bucket_complex],
        axis=0,
        ignore_index=True,
    )

    # keep first occurrence per date
    selected = selected.drop_duplicates(subset=["date"]).reset_index(drop=True)

    # If duplicates reduced total count below desired, fill from a backup ranking
    target_n = n_high_coverage + n_high_report + n_complex
    if len(selected) < target_n:
        backup = date_summary.sort_values(
            ["n_stocks_on_date", "n_report_docs_on_date", "avg_docs_per_stock_on_date", "date"],
            ascending=[False, False, False, True],
        ).copy()
        backup["selection_bucket"] = "backup_fill"

        selected_dates = set(selected["date"])
        for _, row in backup.iterrows():
            if row["date"] not in selected_dates:
                selected = pd.concat([selected, row.to_frame().T], ignore_index=True)
                selected_dates.add(row["date"])
                if len(selected) >= target_n:
                    break

    selected = selected.sort_values("date").reset_index(drop=True)
    return selected


def build_time_windows(anchor_dates_df: pd.DataFrame, lookback_days: int = LOOKBACK_DAYS) -> pd.DataFrame:
    """
    One row per anchor date with [window_start, anchor_date].
    """
    out = anchor_dates_df.copy()
    out["window_start"] = out["date"] - pd.Timedelta(days=lookback_days - 1)
    out = out.rename(columns={"date": "anchor_date"})
    return out


def build_document_master_time_subset(
    document_master_df: pd.DataFrame,
    windows_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Collect all documents whose effective_date falls into at least one anchor-date window.
    Add which anchor dates each document belongs to.
    """
    chunks = []

    for _, row in windows_df.iterrows():
        anchor_date = row["anchor_date"]
        window_start = row["window_start"]

        chunk = document_master_df[
            (document_master_df["effective_date"] >= window_start)
            & (document_master_df["effective_date"] <= anchor_date)
        ].copy()

        if len(chunk) == 0:
            continue

        chunk["anchor_date"] = anchor_date
        chunk["window_start"] = window_start
        chunks.append(chunk)

    if not chunks:
        return pd.DataFrame(columns=list(document_master_df.columns) + ["anchor_dates"])

    stacked = pd.concat(chunks, axis=0, ignore_index=True)

    # collapse to unique documents, preserving all anchor dates they belong to
    grouped = (
        stacked.groupby("announcement_id", as_index=False)
        .agg(
            stock_id=("stock_id", "first"),
            code=("code", "first") if "code" in stacked.columns else ("stock_id", "first"),
            sec_name=("sec_name", "first") if "sec_name" in stacked.columns else ("stock_id", "first"),
            category_code=("category_code", "first") if "category_code" in stacked.columns else ("stock_id", "first"),
            category_name=("category_name", "first") if "category_name" in stacked.columns else ("stock_id", "first"),
            doc_type=("doc_type", "first"),
            doc_group=("doc_group", "first"),
            announcement_time=("announcement_time", "first") if "announcement_time" in stacked.columns else ("effective_date", "first"),
            announce_date=("announce_date", "first") if "announce_date" in stacked.columns else ("effective_date", "first"),
            effective_date=("effective_date", "first"),
            title=("title", "first"),
            pdf_path=("pdf_path", "first") if "pdf_path" in stacked.columns else ("title", "first"),
            txt_path=("txt_path", "first"),
            pages=("pages", "first") if "pages" in stacked.columns else ("title", "first"),
            text_len=("text_len", "first") if "text_len" in stacked.columns else ("title", "first"),
            status=("status", "first") if "status" in stacked.columns else ("title", "first"),
            error=("error", "first") if "error" in stacked.columns else ("title", "first"),
            is_low_text=("is_low_text", "first") if "is_low_text" in stacked.columns else ("title", "first"),
            anchor_dates=("anchor_date", lambda x: sorted(set(pd.to_datetime(list(x))))),
        )
    )

    return grouped


def build_registry_time_subset(
    registry_df: pd.DataFrame,
    anchor_dates_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Keep only stock-day rows whose date is one of the selected anchor dates.
    This is the evaluation surface for ranking comparison.
    """
    anchor_dates = set(pd.to_datetime(anchor_dates_df["date"]))
    out = registry_df[registry_df["date"].isin(anchor_dates)].copy()
    out = out.sort_values(["date", "stock_id"]).reset_index(drop=True)
    return out


def save_outputs(
    date_summary: pd.DataFrame,
    anchor_dates_df: pd.DataFrame,
    windows_df: pd.DataFrame,
    registry_time_subset_df: pd.DataFrame,
    document_master_time_subset_df: pd.DataFrame,
    out_dir: str | Path,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    date_summary.to_csv(out_dir / "date_summary_for_mode_a.csv", index=False, encoding="utf-8-sig")
    anchor_dates_df.to_csv(out_dir / "selected_anchor_dates.csv", index=False, encoding="utf-8-sig")
    windows_df.to_csv(out_dir / "anchor_date_windows.csv", index=False, encoding="utf-8-sig")

    registry_time_subset_df.to_parquet(out_dir / "stock_day_doc_registry_time_subset.parquet", index=False)
    document_master_time_subset_df.to_parquet(out_dir / "document_master_time_subset.parquet", index=False)

    # light manifest
    manifest = anchor_dates_df.merge(
        windows_df[["anchor_date", "window_start"]],
        left_on="date",
        right_on="anchor_date",
        how="left",
    ).drop(columns=["anchor_date"])
    manifest.to_csv(out_dir / "time_subset_manifest.csv", index=False, encoding="utf-8-sig")


def main():
    registry_path = "data/stage2/stock_day_doc_registry.parquet"
    document_master_path = "data/stage2/document_master.parquet"
    out_dir = "data/stage2/mode_a_time_subset"

    registry_df, document_master_df = load_inputs(registry_path, document_master_path)

    date_summary = build_date_summary(registry_df)
    anchor_dates_df = pick_anchor_dates(date_summary, n_high_coverage=2, n_high_report=2, n_complex=1)
    windows_df = build_time_windows(anchor_dates_df, lookback_days=LOOKBACK_DAYS)

    registry_time_subset_df = build_registry_time_subset(registry_df, anchor_dates_df)
    document_master_time_subset_df = build_document_master_time_subset(document_master_df, windows_df)

    save_outputs(
        date_summary=date_summary,
        anchor_dates_df=anchor_dates_df,
        windows_df=windows_df,
        registry_time_subset_df=registry_time_subset_df,
        document_master_time_subset_df=document_master_time_subset_df,
        out_dir=out_dir,
    )

    print("selected anchor dates:")
    print(anchor_dates_df[["date", "selection_bucket", "n_stocks_on_date", "n_docs_on_date", "n_report_docs_on_date", "avg_docs_per_stock_on_date"]])

    print("\nstock-day rows on anchor dates:", len(registry_time_subset_df))
    print("unique stocks on anchor dates:", registry_time_subset_df["stock_id"].nunique())
    print("unique anchor dates:", registry_time_subset_df["date"].nunique())

    print("\ndocuments in rolling windows:", len(document_master_time_subset_df))
    print("unique stocks in rolling windows:", document_master_time_subset_df["stock_id"].nunique())
    print("effective_date range in time subset:",
          document_master_time_subset_df["effective_date"].min(),
          "->",
          document_master_time_subset_df["effective_date"].max())


if __name__ == "__main__":
    main()