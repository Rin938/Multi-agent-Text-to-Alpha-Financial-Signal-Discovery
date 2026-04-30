# src/stage2/preprocess/build_document_master.py

from __future__ import annotations

import bisect
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd

from src.stage2.config import (
    RAW_META_PATH,
    CONVERSION_MANIFEST_PATH,
    STAGE1_SIGNALS_PATH,
    DOCUMENT_MASTER_PATH,
    DEFAULT_EXCHANGE_SUFFIX,
    CATEGORY_CODE_TO_DOC_TYPE,
    CATEGORY_CODE_TO_CN,
    DOC_TYPE_TO_GROUP,
    DOCUMENT_MASTER_COLUMNS,
    COL_ANN_ID,
    COL_CODE,
    COL_STOCK_ID,
    COL_SEC_NAME,
    COL_CATEGORY_CODE,
    COL_CATEGORY_NAME,
    COL_DOC_TYPE,
    COL_DOC_GROUP,
    COL_ANNOUNCEMENT_TIME,
    COL_ANNOUNCE_DATE,
    COL_EFFECTIVE_DATE,
    COL_TITLE,
    COL_PDF_PATH,
    COL_TXT_PATH,
    COL_PAGES,
    COL_TEXT_LEN,
    COL_STATUS,
    COL_ERROR,
    COL_IS_LOW_TEXT,
)


# =========================================================
# Helpers
# =========================================================

def normalize_status(x: object) -> Optional[str]:
    """
    Normalize manifest status into uppercase canonical values.

    Observed raw values include:
    - success
    - low_text
    - extract_fail
    - download_fail
    """
    if pd.isna(x):
        return None

    s = str(x).strip().lower()
    mapping = {
        "success": "SUCCESS",
        "low_text": "LOW_TEXT",
        "extract_fail": "EXTRACT_FAIL",
        "download_fail": "DOWNLOAD_FAIL",
    }
    return mapping.get(s, s.upper())


def code_to_stock_id(code: object, suffix: str = DEFAULT_EXCHANGE_SUFFIX) -> Optional[str]:
    """
    Convert raw 6-digit code like 688002 -> 688002.SH
    """
    if pd.isna(code):
        return None
    code_str = str(code).strip()

    # Handle csv reading as int/float safely
    if code_str.endswith(".0"):
        code_str = code_str[:-2]

    code_str = code_str.zfill(6)
    return f"{code_str}{suffix}"


def ms_to_timestamp(ms: object) -> pd.Timestamp:
    """
    Convert cninfo millisecond timestamp to pandas Timestamp.
    Example: 1650297600000 -> 2022-04-19
    """
    if pd.isna(ms):
        return pd.NaT
    return pd.to_datetime(ms, unit="ms", errors="coerce")


def normalize_to_date(ts: pd.Series) -> pd.Series:
    """
    Convert datetime series to normalized midnight timestamps.
    """
    return pd.to_datetime(ts, errors="coerce").dt.normalize()


def load_trading_calendar(signals_path: Path = STAGE1_SIGNALS_PATH) -> List[pd.Timestamp]:
    """
    Load trading dates from Stage1 signals panel.
    Must return sorted normalized timestamps.
    """
    df = pd.read_parquet(signals_path, columns=["date"])
    dates = pd.to_datetime(df["date"], errors="coerce").dropna().dt.normalize().drop_duplicates()
    dates = dates.sort_values().tolist()
    return dates


def next_trading_day(announce_date: pd.Timestamp, trading_dates: List[pd.Timestamp]) -> pd.Timestamp:
    """
    T+1 rule:
    effective_date = first trading date strictly greater than announce_date

    If no later trading date exists, return NaT.
    """
    if pd.isna(announce_date):
        return pd.NaT

    idx = bisect.bisect_right(trading_dates, announce_date)
    if idx >= len(trading_dates):
        return pd.NaT
    return trading_dates[idx]


def assert_required_columns(df: pd.DataFrame, required_cols: Iterable[str], df_name: str) -> None:
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{df_name} is missing required columns: {missing}")


# =========================================================
# Loaders
# =========================================================

def load_raw_metadata(meta_path: Path = RAW_META_PATH) -> pd.DataFrame:
    """
    Load crawler metadata and standardize column names.
    """
    df = pd.read_csv(meta_path)

    required = [
        "announcementId",
        "code",
        "secName",
        "category_code",
        "category_name",
        "announcementTime",
        "title",
        "pdf_url",
    ]
    assert_required_columns(df, required, "raw metadata")

    df = df.rename(
        columns={
            "announcementId": COL_ANN_ID,
            "code": COL_CODE,
            "secName": COL_SEC_NAME,
            "category_code": COL_CATEGORY_CODE,
            "category_name": COL_CATEGORY_NAME,
            "announcementTime": COL_ANNOUNCEMENT_TIME,
            "title": COL_TITLE,
        }
    )

    # Keep only columns useful for document_master
    keep_cols = [
        COL_ANN_ID,
        COL_CODE,
        COL_SEC_NAME,
        COL_CATEGORY_CODE,
        COL_CATEGORY_NAME,
        COL_ANNOUNCEMENT_TIME,
        COL_TITLE,
        "pdf_url",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()

    return df


def load_conversion_manifest(manifest_path: Path = CONVERSION_MANIFEST_PATH) -> pd.DataFrame:
    """
    Load conversion manifest and standardize column names.
    """
    df = pd.read_csv(manifest_path)

    required = [
        "announcementId",
        "pdf_path",
        "txt_path",
        "pages",
        "text_len",
        "status",
        "error",
    ]
    assert_required_columns(df, required, "conversion manifest")

    df = df.rename(
        columns={
            "announcementId": COL_ANN_ID,
            "code": COL_CODE,
            "secName": COL_SEC_NAME,
            "category_code": COL_CATEGORY_CODE,
            "category_name": COL_CATEGORY_NAME,
            "announcementTime": COL_ANNOUNCEMENT_TIME,
            "title": COL_TITLE,
            "pdf_path": COL_PDF_PATH,
            "txt_path": COL_TXT_PATH,
            "pages": COL_PAGES,
            "text_len": COL_TEXT_LEN,
            "status": COL_STATUS,
            "error": COL_ERROR,
        }
    )

    keep_cols = [
        COL_ANN_ID,
        COL_PDF_PATH,
        COL_TXT_PATH,
        COL_PAGES,
        COL_TEXT_LEN,
        COL_STATUS,
        COL_ERROR,
    ]
    df = df[keep_cols].copy()

    return df


# =========================================================
# Enrichment
# =========================================================

def enrich_document_master(
    df: pd.DataFrame,
    trading_dates: List[pd.Timestamp],
) -> pd.DataFrame:
    """
    Enrich merged dataframe into final document_master schema.
    """
    out = df.copy()

    # ID / code fields
    out[COL_ANN_ID] = out[COL_ANN_ID].astype("Int64")
    out[COL_CODE] = out[COL_CODE].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    out[COL_STOCK_ID] = out[COL_CODE].apply(code_to_stock_id)

    # Category mapping
    out[COL_DOC_TYPE] = out[COL_CATEGORY_CODE].map(CATEGORY_CODE_TO_DOC_TYPE)
    out[COL_DOC_GROUP] = out[COL_DOC_TYPE].map(DOC_TYPE_TO_GROUP)

    # Fill category_name if missing
    if COL_CATEGORY_NAME in out.columns:
        out[COL_CATEGORY_NAME] = out[COL_CATEGORY_NAME].fillna(
            out[COL_CATEGORY_CODE].map(CATEGORY_CODE_TO_CN)
        )
    else:
        out[COL_CATEGORY_NAME] = out[COL_CATEGORY_CODE].map(CATEGORY_CODE_TO_CN)

    # Time fields
    out[COL_ANNOUNCEMENT_TIME] = out[COL_ANNOUNCEMENT_TIME].apply(ms_to_timestamp)
    out[COL_ANNOUNCE_DATE] = normalize_to_date(out[COL_ANNOUNCEMENT_TIME])

    out[COL_EFFECTIVE_DATE] = out[COL_ANNOUNCE_DATE].apply(
        lambda d: next_trading_day(d, trading_dates)
    )

    # Status normalization
    out[COL_STATUS] = out[COL_STATUS].apply(normalize_status)
    out[COL_IS_LOW_TEXT] = (out[COL_STATUS] == "LOW_TEXT").astype("int8")

    # Numeric cleanup
    out[COL_PAGES] = pd.to_numeric(out[COL_PAGES], errors="coerce").astype("Int64")
    out[COL_TEXT_LEN] = pd.to_numeric(out[COL_TEXT_LEN], errors="coerce").astype("Int64")

    # String cleanup
    for c in [
        COL_SEC_NAME,
        COL_CATEGORY_CODE,
        COL_CATEGORY_NAME,
        COL_DOC_TYPE,
        COL_DOC_GROUP,
        COL_TITLE,
        COL_PDF_PATH,
        COL_TXT_PATH,
        COL_STATUS,
        COL_ERROR,
    ]:
        if c in out.columns:
            out[c] = out[c].astype("string")

    return out


# =========================================================
# Validation / Audit
# =========================================================

def validate_document_master(df: pd.DataFrame, trading_dates: List[pd.Timestamp]) -> None:
    """
    Hard validation. Raise if severe issues exist.
    """
    # 1. Primary key uniqueness
    if df[COL_ANN_ID].isna().any():
        raise ValueError("document_master has missing announcement_id")

    dup_n = df[COL_ANN_ID].duplicated().sum()
    if dup_n > 0:
        dup_sample = df.loc[df[COL_ANN_ID].duplicated(keep=False), [COL_ANN_ID]].head(10)
        raise ValueError(
            f"document_master has {dup_n} duplicated announcement_id rows. "
            f"Sample:\n{dup_sample}"
        )

    # 2. Required non-null core columns
    required_non_null = [
        COL_STOCK_ID,
        COL_CODE,
        COL_CATEGORY_CODE,
        COL_DOC_TYPE,
        COL_DOC_GROUP,
        COL_ANNOUNCE_DATE,
    ]
    for c in required_non_null:
        null_n = df[c].isna().sum()
        if null_n > 0:
            raise ValueError(f"document_master column {c} has {null_n} null values")

    # 3. effective_date should either be trading date or NaT at tail
    trading_set = set(trading_dates)
    bad_effective = df[
        df[COL_EFFECTIVE_DATE].notna() & ~df[COL_EFFECTIVE_DATE].isin(trading_set)
    ]
    if len(bad_effective) > 0:
        raise ValueError(
            f"Found {len(bad_effective)} rows whose effective_date is not in trading calendar"
        )

    # 4. doc_group should be limited
    valid_groups = {"report", "event", "governance"}
    bad_group = df[df[COL_DOC_GROUP].notna() & ~df[COL_DOC_GROUP].isin(valid_groups)]
    if len(bad_group) > 0:
        raise ValueError(f"Found invalid doc_group values: {bad_group[COL_DOC_GROUP].unique()}")

    # 5. status sanity
    valid_statuses = {"SUCCESS", "LOW_TEXT", "EXTRACT_FAIL", "DOWNLOAD_FAIL"}
    bad_status = df[df[COL_STATUS].notna() & ~df[COL_STATUS].isin(valid_statuses)]
    if len(bad_status) > 0:
        raise ValueError(f"Found invalid status values: {bad_status[COL_STATUS].unique()}")


def print_document_master_audit(df: pd.DataFrame) -> None:
    """
    Lightweight audit summary for debugging / sanity check.
    """
    print("\n========== document_master audit ==========")
    print(f"rows: {len(df):,}")
    print(f"unique announcement_id: {df[COL_ANN_ID].nunique():,}")
    print(f"unique stock_id: {df[COL_STOCK_ID].nunique():,}")

    dmin = df[COL_ANNOUNCE_DATE].min()
    dmax = df[COL_ANNOUNCE_DATE].max()
    print(f"announce_date range: {dmin} -> {dmax}")

    emin = df[COL_EFFECTIVE_DATE].min()
    emax = df[COL_EFFECTIVE_DATE].max()
    print(f"effective_date range: {emin} -> {emax}")

    print("\nstatus distribution:")
    print(df[COL_STATUS].value_counts(dropna=False).sort_index())

    print("\ndoc_group distribution:")
    print(df[COL_DOC_GROUP].value_counts(dropna=False).sort_index())

    print("\ndoc_type distribution:")
    print(df[COL_DOC_TYPE].value_counts(dropna=False).sort_index())

    print("\nmissing txt_path:", int(df[COL_TXT_PATH].isna().sum()))
    print("missing effective_date:", int(df[COL_EFFECTIVE_DATE].isna().sum()))
    print("low_text rows:", int(df[COL_IS_LOW_TEXT].sum()))
    print("===========================================\n")


# =========================================================
# Main builder
# =========================================================

def build_document_master(
    meta_path: Path = RAW_META_PATH,
    manifest_path: Path = CONVERSION_MANIFEST_PATH,
    signals_path: Path = STAGE1_SIGNALS_PATH,
    output_path: Path = DOCUMENT_MASTER_PATH,
    save: bool = True,
) -> pd.DataFrame:
    """
    Build document_master from:
    - crawler metadata
    - conversion manifest
    - trading calendar from Stage1 signals
    """
    meta_df = load_raw_metadata(meta_path)
    manifest_df = load_conversion_manifest(manifest_path)
    trading_dates = load_trading_calendar(signals_path)

    # Left join on metadata universe
    # Rationale:
    # - metadata defines intended document universe
    # - manifest adds conversion result / paths / status
    df = meta_df.merge(
        manifest_df,
        on=COL_ANN_ID,
        how="left",
        suffixes=("_meta", "_manifest"),
    )

    # Prefer metadata values for semantic identity fields,
    # but if any are missing, backfill from manifest duplicates if present.
    # (In current keep_cols manifest duplicates are dropped, but this block
    # remains harmless and future-proof.)

    df = enrich_document_master(df, trading_dates)

    # Reorder columns
    for c in DOCUMENT_MASTER_COLUMNS:
        if c not in df.columns:
            df[c] = pd.NA
    df = df[DOCUMENT_MASTER_COLUMNS].copy()

    validate_document_master(df, trading_dates)
    print_document_master_audit(df)

    if save:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        print(f"Saved document_master to: {output_path}")

    return df


# =========================================================
# CLI
# =========================================================

if __name__ == "__main__":
    build_document_master()