#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
repair_conversion_manifest.py

Purpose
-------
Repair an existing conversion_manifest.csv after an interrupted / resumed run.

Typical issue this fixes:
- txt already exists
- pdf already exists
- but manifest row has missing pages / text_len / status because previous run was interrupted
  before manifest was fully written.

What this script does
---------------------
For each row in conversion_manifest.csv:
1) If txt exists, recompute text_len from txt
2) If pages is missing and pdf exists, recompute pages from pdf
3) If txt exists:
   - status -> LOW_TEXT if text_len < low_text_threshold
   - else status -> success
4) If pdf missing / txt missing / paths invalid, keep original status unless clear repair is possible
5) Write a repaired CSV (by default overwrite original, or save to a new path)

Usage
-----
python repair_conversion_manifest.py

You can modify the Config section below as needed.
"""

from __future__ import annotations

import os
import re
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import pandas as pd

# -----------------------------
# Optional PDF page counters
# -----------------------------
PDFPLUMBER_OK = True
PYPDF2_OK = True

try:
    import pdfplumber  # type: ignore
except Exception:
    PDFPLUMBER_OK = False

try:
    from PyPDF2 import PdfReader  # type: ignore
except Exception:
    PYPDF2_OK = False


@dataclass
class Config:
    manifest_path: str = "/Users/wuruilin/Desktop/finstage1/text_data/manifests/conversion_manifest.csv"

    # If None, overwrite original manifest_path
    output_path: Optional[str] = None

    low_text_threshold: int = 300

    # If True, rows with existing txt will have status normalized to success/LOW_TEXT
    normalize_status_from_files: bool = True

    # If True, will try to fill pages from pdf whenever pages missing
    repair_pages: bool = True

    # If True, will try to fill text_len from txt whenever text_len missing
    repair_text_len: bool = True


def is_missing(x) -> bool:
    if x is None:
        return True
    if isinstance(x, float) and math.isnan(x):
        return True
    s = str(x).strip()
    return s == "" or s.lower() == "nan"


def safe_int(x) -> Optional[int]:
    if is_missing(x):
        return None
    s = str(x).strip()
    try:
        return int(float(s))
    except Exception:
        return None


def count_pages(pdf_path: str) -> Optional[int]:
    if not os.path.exists(pdf_path):
        return None

    if PDFPLUMBER_OK:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                return len(pdf.pages)
        except Exception:
            pass

    if PYPDF2_OK:
        try:
            reader = PdfReader(pdf_path)
            return len(reader.pages)
        except Exception:
            pass

    return None


def count_text_len(txt_path: str) -> Optional[int]:
    if not os.path.exists(txt_path):
        return None
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read()
        return len(text)
    except Exception:
        return None


def main():
    cfg = Config()

    if not os.path.exists(cfg.manifest_path):
        raise FileNotFoundError(f"Manifest not found: {cfg.manifest_path}")

    out_path = cfg.output_path or cfg.manifest_path

    df = pd.read_csv(cfg.manifest_path, dtype=str, keep_default_na=False)

    required_cols = [
        "announcementId",
        "pdf_path",
        "txt_path",
        "pages",
        "text_len",
        "status",
        "error",
    ]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Manifest missing required columns: {missing_cols}")

    total = len(df)
    repaired_pages = 0
    repaired_text_len = 0
    normalized_status = 0
    txt_exists_count = 0
    pdf_exists_count = 0

    for idx in range(total):
        pdf_path = str(df.at[idx, "pdf_path"]).strip()
        txt_path = str(df.at[idx, "txt_path"]).strip()
        old_status = str(df.at[idx, "status"]).strip()

        txt_exists = os.path.exists(txt_path)
        pdf_exists = os.path.exists(pdf_path)

        if txt_exists:
            txt_exists_count += 1
        if pdf_exists:
            pdf_exists_count += 1

        # 1) repair text_len from txt
        text_len_val = safe_int(df.at[idx, "text_len"])
        if cfg.repair_text_len and txt_exists and text_len_val is None:
            tl = count_text_len(txt_path)
            if tl is not None:
                df.at[idx, "text_len"] = str(tl)
                text_len_val = tl
                repaired_text_len += 1

        # 2) repair pages from pdf
        pages_val = safe_int(df.at[idx, "pages"])
        if cfg.repair_pages and pdf_exists and pages_val is None:
            pg = count_pages(pdf_path)
            if pg is not None:
                df.at[idx, "pages"] = str(pg)
                pages_val = pg
                repaired_pages += 1

        # 3) normalize status if txt exists
        if cfg.normalize_status_from_files and txt_exists:
            # If txt exists, extraction did happen successfully at some point.
            # Only preserve DOWNLOAD_FAIL if txt truly absent.
            if text_len_val is None:
                tl = count_text_len(txt_path)
                if tl is not None:
                    text_len_val = tl
                    df.at[idx, "text_len"] = str(tl)
                    repaired_text_len += 1

            if text_len_val is not None:
                new_status = "LOW_TEXT" if text_len_val < cfg.low_text_threshold else "success"
                if old_status != new_status:
                    df.at[idx, "status"] = new_status
                    # clear stale error if file-backed success
                    if new_status == "success":
                        df.at[idx, "error"] = ""
                    elif new_status == "LOW_TEXT":
                        df.at[idx, "error"] = f"text_len<{cfg.low_text_threshold}"
                    normalized_status += 1

        # 4) If txt missing but status says success, do not silently trust it
        # Keep original row as-is; researcher can inspect later.

        if (idx + 1) % 1000 == 0 or (idx + 1) == total:
            print(
                f"[PROGRESS] {idx + 1}/{total} | "
                f"repaired_text_len={repaired_text_len} repaired_pages={repaired_pages} normalized_status={normalized_status}"
            )

    # Sort is optional; preserve original order
    df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("\n[DONE]")
    print(f"Input manifest : {cfg.manifest_path}")
    print(f"Output manifest: {out_path}")
    print(f"Rows: {total}")
    print(f"TXT exists rows: {txt_exists_count}")
    print(f"PDF exists rows: {pdf_exists_count}")
    print(f"Repaired text_len: {repaired_text_len}")
    print(f"Repaired pages: {repaired_pages}")
    print(f"Normalized status: {normalized_status}")
    print("\nFinal status distribution:")
    print(df["status"].value_counts(dropna=False))


if __name__ == "__main__":
    main()