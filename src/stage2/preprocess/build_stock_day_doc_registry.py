# src/stage2/preprocess/build_stock_day_doc_registry.py

from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from src.stage2.config import (
    DOCUMENT_MASTER_PATH,
    STAGE2_DATA_DIR,
    COL_ANN_ID,
    COL_STOCK_ID,
    COL_DOC_TYPE,
    COL_DOC_GROUP,
    COL_EFFECTIVE_DATE,
    COL_TITLE,
    COL_TXT_PATH,
    COL_TEXT_LEN,
    COL_IS_LOW_TEXT,
)

STOCK_DAY_DOC_REGISTRY_PATH = STAGE2_DATA_DIR / "stock_day_doc_registry.parquet"

COL_DATE = "date"

REGISTRY_COLUMNS = [
    COL_DATE,
    COL_STOCK_ID,
    "announcement_ids",
    "doc_types",
    "doc_groups",
    "titles",
    "txt_paths",
    "n_docs_total",
    "n_report_docs",
    "n_event_docs",
    "n_governance_docs",
    "avg_text_len",
    "max_text_len",
    "has_low_text_doc",
]


def _to_python_list(series: pd.Series) -> List:
    """
    Convert a pandas Series to a clean Python list, dropping NA.
    """
    vals = series.dropna().tolist()
    return vals


def _agg_unique_list(series: pd.Series) -> List:
    """
    Preserve first-seen order while removing duplicates and NA.
    """
    seen = set()
    out = []
    for x in series.dropna().tolist():
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _agg_titles(series: pd.Series) -> List[str]:
    """
    Keep raw titles in first-seen order, dropping missing values.
    """
    return _to_python_list(series.astype("string"))


def _agg_paths(series: pd.Series) -> List[str]:
    """
    Keep txt paths in first-seen order, dropping missing values.
    """
    return _to_python_list(series.astype("string"))


def _count_group(series: pd.Series, group_name: str) -> int:
    return int((series == group_name).sum())


def validate_registry(df: pd.DataFrame) -> None:
    """
    Basic hard checks.
    """
    required_cols = REGISTRY_COLUMNS
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"registry missing required columns: {missing}")

    if df[[COL_DATE, COL_STOCK_ID]].isna().any().any():
        raise ValueError("registry has missing (date, stock_id) keys")

    dup_n = df.duplicated(subset=[COL_DATE, COL_STOCK_ID]).sum()
    if dup_n > 0:
        raise ValueError(f"registry has {dup_n} duplicated (date, stock_id) rows")

    for c in ["n_docs_total", "n_report_docs", "n_event_docs", "n_governance_docs"]:
        if (df[c] < 0).any():
            raise ValueError(f"registry column {c} contains negative values")

    if (df["n_docs_total"] == 0).any():
        raise ValueError("registry should not contain rows with n_docs_total == 0")

    if (df["n_report_docs"] + df["n_event_docs"] + df["n_governance_docs"] != df["n_docs_total"]).any():
        raise ValueError("group counts do not sum to n_docs_total for some rows")


def print_registry_audit(df: pd.DataFrame) -> None:
    print("\n========== stock_day_doc_registry audit ==========")
    print(f"rows: {len(df):,}")
    print(f"unique stock_id: {df[COL_STOCK_ID].nunique():,}")
    print(f"date range: {df[COL_DATE].min()} -> {df[COL_DATE].max()}")
    print(f"avg docs per row: {df['n_docs_total'].mean():.3f}")
    print(f"max docs per row: {df['n_docs_total'].max():.0f}")
    print(f"rows with low_text docs: {int(df['has_low_text_doc'].sum()):,}")

    print("\nn_docs_total distribution:")
    print(df["n_docs_total"].value_counts().sort_index().head(20))

    print("\n=================================================\n")


def build_stock_day_doc_registry(
    document_master_path: Path = DOCUMENT_MASTER_PATH,
    output_path: Path = STOCK_DAY_DOC_REGISTRY_PATH,
    save: bool = True,
) -> pd.DataFrame:
    """
    Build stock-day document registry from document_master.

    One row per (effective_date, stock_id), containing:
    - list of active documents effective on that day
    - document type/group lists
    - title / txt_path lists
    - simple counts and length stats
    """
    df = pd.read_parquet(document_master_path)

    # Keep only rows with a valid effective date and usable document identity
    df = df[
        df[COL_EFFECTIVE_DATE].notna()
        & df[COL_STOCK_ID].notna()
        & df[COL_ANN_ID].notna()
    ].copy()

    # Rename effective_date -> date for downstream panel consistency
    df = df.rename(columns={COL_EFFECTIVE_DATE: COL_DATE})

    # Optional: if later you want to filter only usable analysis statuses,
    # do it here. For now we keep all documents that reached document_master,
    # including SUCCESS / LOW_TEXT / fail rows, because registry is a factual table.
    # Downstream analysis/factor layers can choose stricter filters if needed.

    grouped = (
        df.groupby([COL_DATE, COL_STOCK_ID], as_index=False)
        .agg(
            announcement_ids=(COL_ANN_ID, _agg_unique_list),
            doc_types=(COL_DOC_TYPE, _agg_unique_list),
            doc_groups=(COL_DOC_GROUP, _agg_unique_list),
            titles=(COL_TITLE, _agg_titles),
            txt_paths=(COL_TXT_PATH, _agg_paths),
            n_docs_total=(COL_ANN_ID, "count"),
            n_report_docs=(COL_DOC_GROUP, lambda s: _count_group(s, "report")),
            n_event_docs=(COL_DOC_GROUP, lambda s: _count_group(s, "event")),
            n_governance_docs=(COL_DOC_GROUP, lambda s: _count_group(s, "governance")),
            avg_text_len=(COL_TEXT_LEN, lambda s: float(pd.to_numeric(s, errors="coerce").dropna().mean())
                          if pd.to_numeric(s, errors="coerce").dropna().shape[0] > 0 else pd.NA),
            max_text_len=(COL_TEXT_LEN, lambda s: int(pd.to_numeric(s, errors="coerce").dropna().max())
                          if pd.to_numeric(s, errors="coerce").dropna().shape[0] > 0 else pd.NA),
            has_low_text_doc=(COL_IS_LOW_TEXT, lambda s: int((pd.to_numeric(s, errors="coerce").fillna(0) > 0).any())),
        )
        .copy()
    )

    # Type cleanup
    grouped[COL_DATE] = pd.to_datetime(grouped[COL_DATE], errors="coerce").dt.normalize()
    grouped[COL_STOCK_ID] = grouped[COL_STOCK_ID].astype("string")

    for c in ["n_docs_total", "n_report_docs", "n_event_docs", "n_governance_docs", "has_low_text_doc"]:
        grouped[c] = pd.to_numeric(grouped[c], errors="coerce").astype("Int64")

    grouped["avg_text_len"] = pd.to_numeric(grouped["avg_text_len"], errors="coerce")
    grouped["max_text_len"] = pd.to_numeric(grouped["max_text_len"], errors="coerce").astype("Int64")

    # Reorder columns
    for c in REGISTRY_COLUMNS:
        if c not in grouped.columns:
            grouped[c] = pd.NA
    grouped = grouped[REGISTRY_COLUMNS].sort_values([COL_DATE, COL_STOCK_ID]).reset_index(drop=True)

    validate_registry(grouped)
    print_registry_audit(grouped)

    if save:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        grouped.to_parquet(output_path, index=False)
        print(f"Saved stock_day_doc_registry to: {output_path}")

    return grouped


if __name__ == "__main__":
    build_stock_day_doc_registry()