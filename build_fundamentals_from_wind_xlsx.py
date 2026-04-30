# build_fundamentals_from_wind_xlsx.py
"""
Batch-process Wind-exported xlsx files (each file has 20 stock sheets; total 4 files ~80 stocks),
convert to long-format parquet, and (optionally) create a features parquet for Stage-1 merge.

Assumptions about each stock sheet:
- Row 0 contains stock_id somewhere (often column 1 has like "688188.SH")
- Row 1: Chinese headers (ignored)
- Row 2: English field names (USE THIS as column names)
- Data starts from row 3
- First column is Date (or 'Date')

What this script does:
1) Reads all *.xlsx in a directory (default: data/raw_xlsx)
2) For every sheet in every xlsx:
   - Extract stock_id
   - Use row-2 as header
   - Keep data rows (from row-3 onward)
   - Standardize columns, parse date, numeric coercion
3) Concats all sheets into one long dataframe
4) Forward-fills low-frequency columns per stock_id (NO decay)
5) Saves:
   - data/processed/fundamental_raw_panel.parquet (keeps raw fundamental primitives)
   - data/processed/fundamental_features.parquet (Stage-1 usable features; currently includes FCF_yield)
"""

import os
import re
import glob
import argparse
from typing import Optional, Tuple, List

import numpy as np
import pandas as pd


STOCK_ID_REGEX = re.compile(r"\b\d{6}\.SH\b")


def extract_stock_id_from_sheet(df_raw: pd.DataFrame) -> Optional[str]:
    """
    Try to find '688188.SH' etc in the first few rows/cells.
    """
    # Search a small block (first 3 rows, first 6 cols) first
    block = df_raw.iloc[:3, :6].astype(str).values.flatten().tolist()
    for cell in block:
        m = STOCK_ID_REGEX.search(cell)
        if m:
            return m.group(0)

    # Fallback: scan first 10x10 block
    block2 = df_raw.iloc[:10, :10].astype(str).values.flatten().tolist()
    for cell in block2:
        m = STOCK_ID_REGEX.search(cell)
        if m:
            return m.group(0)

    return None


def parse_one_sheet(
    xlsx_path: str,
    sheet_name: str,
    ffill_cols: List[str],
) -> Optional[pd.DataFrame]:
    """
    Parse a single stock sheet into long-format rows:
        date, stock_id, name, <fundamental cols...>
    """
    # Read raw with no header so we can manually pick row-2 for column names
    df_raw = pd.read_excel(xlsx_path, sheet_name=sheet_name, header=None)

    if df_raw.shape[0] < 5 or df_raw.shape[1] < 2:
        return None

    stock_id = extract_stock_id_from_sheet(df_raw)
    if stock_id is None:
        # If cannot find stock_id, skip (or you can raise)
        print(f"[WARN] stock_id not found in {os.path.basename(xlsx_path)}::{sheet_name}, skipped.")
        return None

    # Row 2 is English header (0-indexed)
    header_row = df_raw.iloc[3].tolist() 
    header_row = [str(x).strip() if str(x).strip() != "nan" else "" for x in header_row]

    # Data from row 3 onwards
    df = df_raw.iloc[4:].copy()  
    df.columns = header_row

    # Drop empty columns (common from Excel exports)
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    if "Date" not in df.columns:
        # sometimes first col still named '日期' or blank; try first column
        first_col = df.columns[0]
        df = df.rename(columns={first_col: "Date"})

    df = df.rename(columns={"Date": "date"}).copy()

    # Add identifiers
    df["stock_id"] = stock_id
    df["name"] = sheet_name

    # Parse date
    if not np.issubdtype(df["date"].dtype, np.datetime64):
        df["date"] = pd.to_datetime(df["date"], errors="coerce", format="%Y-%m-%d")
    else:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df = df.dropna(subset=["date"])

    id_cols = {"date", "stock_id", "name"}
    for c in df.columns:
        if c not in id_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.sort_values("date")
    return df


def post_process_and_save(
    df_all: pd.DataFrame,
    out_raw_path: str,
    out_feat_path: str,
    ffill_cols: List[str],
) -> Tuple[str, str]:
    """
    - Forward-fill selected low-frequency columns per stock_id (NO decay)
    - Create features (FCF_yield) from val_mvtofcff
    - Save raw and features parquet
    """
    df_all = df_all.sort_values(["stock_id", "date"]).copy()

    # 1) Forward-fill the low-frequency columns you specified
    #    (only for columns that actually exist)
    existing_ffill = [c for c in ffill_cols if c in df_all.columns]
    if existing_ffill:
        df_all[existing_ffill] = (
            df_all.groupby("stock_id", group_keys=False)[existing_ffill].ffill()
        )

    # Save raw panel (keep primitives)
    os.makedirs(os.path.dirname(out_raw_path), exist_ok=True)
    df_all.to_parquet(out_raw_path, index=False)
    print(f"[OK] Saved raw fundamentals panel -> {out_raw_path} | shape={df_all.shape}")

    # 2) Build features for Stage-1 merge (minimal set; adjust as needed)
    df_feat = df_all[["date", "stock_id", "name"]].copy()

    # Carry over core columns if present
    keep_cols = [
        # profitability
        "fa_roe_ttm", "fa_roa_ttm", "grossprofitmargin_ttm2",
        # investment
        "yoy_assets", "yoy_fixedassets",
        # value add-ons
        "val_btopindu_sw", "val_dividendyield3",
        # quality primitives (keep for future scaling even if not used now)
        "fa_debttoasset", "fa_profit_ttm", "fa_operactcashflow_ttm",
        # needed for FCF_yield transform
        "val_mvtofcff",
    ]
    keep_cols = [c for c in keep_cols if c in df_all.columns]
    if keep_cols:
        df_feat = pd.concat([df_feat, df_all[keep_cols]], axis=1)

    # FCF_yield = 1 / val_mvtofcff with sane guards
    if "val_mvtofcff" in df_feat.columns:
        x = df_feat["val_mvtofcff"].astype(float)

        # invalid if NaN, 0, or extremely close to 0; also if negative (FCFF could be negative)
        # For now: set invalid to NaN; you can revise later.
        invalid = x.isna() | (np.abs(x) < 1e-6)

        fcf_yield = np.where(~invalid, 1.0 / x, np.nan)
        df_feat["FCF_yield"] = fcf_yield

        # (optional) winsorize FCF_yield cross-section later in factor pipeline, not here
        # Drop original val_mvtofcff from features (keep it in raw)
        df_feat = df_feat.drop(columns=["val_mvtofcff", "roe_ttm2", "roa2_ttm2"], errors="ignore")

    os.makedirs(os.path.dirname(out_feat_path), exist_ok=True)
    df_feat.to_parquet(out_feat_path, index=False)
    print(f"[OK] Saved fundamentals features -> {out_feat_path} | shape={df_feat.shape}")

    return out_raw_path, out_feat_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", type=str, default="data/raw_xlsx",
                        help="Directory containing the 4 Wind xlsx files.")
    parser.add_argument("--pattern", type=str, default="*.xlsx",
                        help="Glob pattern for xlsx files.")
    parser.add_argument("--out_raw", type=str, default="data/processed/fundamental_raw_panel.parquet")
    parser.add_argument("--out_feat", type=str, default="data/processed/fundamental_features.parquet")
    args = parser.parse_args()

    xlsx_files = sorted(glob.glob(os.path.join(args.in_dir, args.pattern)))
    if not xlsx_files:
        raise FileNotFoundError(f"No xlsx files found under {args.in_dir} with pattern {args.pattern}")

    # Columns that are low-frequency / sparse and should be carried forward per stock (NO decay)
    # You can add PIT fields too (safe), but focus on the sparse ones you mentioned.
    ffill_cols = [
        "grossprofitmargin_ttm2",
        "yoy_assets",
        "yoy_fixedassets",
        # You may also ffill PIT columns as an extra safety:
        "fa_roe_ttm",
        "fa_roa_ttm",
        "fa_debttoasset",
        "fa_profit_ttm",
        "fa_operactcashflow_ttm",
        "val_btopindu_sw",
        "val_dividendyield3",
        "val_mvtofcff",
        "roe_ttm2",
        "roa2_ttm2",
    ]

    all_parts = []
    for fp in xlsx_files:
        print(f"\n[INFO] Processing file: {os.path.basename(fp)}")
        xl = pd.ExcelFile(fp)
        sheet_names = [s for s in xl.sheet_names if str(s).strip() != ""]
        print(f"[INFO] Found {len(sheet_names)} sheets")

        for s in sheet_names:
            df_sheet = parse_one_sheet(fp, s, ffill_cols=ffill_cols)
            if df_sheet is not None and len(df_sheet) > 0:
                all_parts.append(df_sheet)

    if not all_parts:
        raise RuntimeError("No valid sheets parsed. Check your xlsx format and header rows.")

    df_all = pd.concat(all_parts, axis=0, ignore_index=True)

    # Basic sanity checks
    df_all = df_all.drop_duplicates(subset=["date", "stock_id"], keep="last")
    print(f"\n[INFO] Concatenated fundamentals: shape={df_all.shape}")
    print("[INFO] Sample columns:", df_all.columns.tolist()[:20])

    post_process_and_save(
        df_all=df_all,
        out_raw_path=args.out_raw,
        out_feat_path=args.out_feat,
        ffill_cols=ffill_cols,
    )

    print("\n[DONE] Fundamentals xlsx -> parquet pipeline complete.")


if __name__ == "__main__":
    main()
