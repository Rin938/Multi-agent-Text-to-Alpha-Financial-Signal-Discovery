#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pdf_batch_converter_v2.py  (drop-in replacement for 2.pdf_batch_converter.py)

Goal (Stage2):
- Input: cninfo_meta_kc50_2022-01-01_2025-06-30.csv (output of Stage1 crawler)
- Output (created ONE LEVEL ABOVE this .py file):
    ../text_data/
        pdf/          (downloaded PDFs)
        txt/          (extracted texts)
        manifests/    (conversion_manifest.csv, logs)

Features:
- ThreadPool-based parallel download + PDF->TXT extraction
- Resume support using manifest + file existence
- Robust extraction: pdfplumber -> PyPDF2 -> pdfminer.six fallback
- Page separators in txt for downstream NLP
- Manifest records per announcementId: paths, text length, pages, status, errors

Usage:
    python 2.pdf_batch_converter.py
(or rename this file to 2.pdf_batch_converter.py)
"""

from __future__ import annotations

import os
import re
import csv
import time
import json
import math
import shutil
import random
import hashlib
import traceback
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple

import requests
import pandas as pd

from concurrent.futures import ThreadPoolExecutor, as_completed

# -----------------------------
# Optional PDF libraries
# -----------------------------
PDFPLUMBER_OK = True
PYPDF2_OK = True
PDFMINER_OK = True

try:
    import pdfplumber  # type: ignore
except Exception:
    PDFPLUMBER_OK = False

try:
    from PyPDF2 import PdfReader  # type: ignore
except Exception:
    PYPDF2_OK = False

try:
    from pdfminer.high_level import extract_text as pdfminer_extract_text  # type: ignore
except Exception:
    PDFMINER_OK = False


# ============================================================
# Config
# ============================================================

@dataclass
class Config:
    # ---- Input ----
    meta_csv: str = "cninfo_meta_kc50_2022-01-01_2025-06-30.csv"

    # ---- Output root: ONE LEVEL ABOVE this script ----
    output_root_foldername: str = "text_data"  # will be created at ../text_data/

    # ---- Subfolders under output_root ----
    pdf_subdir: str = "pdf"
    txt_subdir: str = "txt"
    manifest_subdir: str = "manifests"
    manifest_filename: str = "conversion_manifest.csv"

    # ---- Controls ----
    max_workers: int = 12
    timeout: int = 30
    max_retries: int = 5
    backoff_base: float = 1.5
    jitter: float = 0.25

    # ---- Filters ----
    # Keep None to process all categories in meta_csv.
    # Example: ["category_ndbg_szsh", "category_bndbg_szsh"]
    filter_category_codes: Optional[List[str]] = None

    # Keep None to process all stocks in meta_csv.
    # Example: ["688289", "688083"]
    filter_codes: Optional[List[str]] = None

    # ---- Extraction quality ----
    low_text_threshold: int = 300  # char count; below -> status LOW_TEXT (still saved)
    add_page_separators: bool = True

    # ---- Networking headers (cninfo stable) ----
    user_agent: str = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36"
    )
    referer: str = "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search&lastPage=index"


# ============================================================
# Helpers
# ============================================================

def _script_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _output_root(cfg: Config) -> str:
    # "one level above this .py file"
    parent = os.path.dirname(_script_dir())
    return os.path.join(parent, cfg.output_root_foldername)


def _safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _norm_date(s: Any) -> str:
    """Normalize date-like string to YYYY-MM-DD if possible; otherwise return str(s)."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    ss = str(s).strip()
    if not ss:
        return ""
    # common formats: "2024-08-30 00:00:00", "2024-08-30", "20240830"
    try:
        if re.fullmatch(r"\d{8}", ss):
            dt = datetime.strptime(ss, "%Y%m%d")
            return dt.strftime("%Y-%m-%d")
        # keep only first 10 if has time
        if len(ss) >= 10 and re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", ss):
            return ss[:10]
    except Exception:
        pass
    return ss


def _clean_text_basic(text: str) -> str:
    """Light cleaning: normalize spaces/lines, remove excessive blank lines."""
    if not text:
        return ""
    # Normalize Windows newlines
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove trailing spaces on each line
    text = "\n".join([ln.rstrip() for ln in text.split("\n")])
    # Collapse 4+ blank lines to 2
    text = re.sub(r"\n{4,}", "\n\n", text)
    return text.strip() + "\n"


def _is_pdf_bytes(b: bytes) -> bool:
    return b[:4] == b"%PDF"


def _hash_url(url: str) -> str:
    return hashlib.md5(url.encode("utf-8")).hexdigest()


# ============================================================
# Manifest I/O
# ============================================================

MANIFEST_COLUMNS = [
    "announcementId",
    "code",
    "secName",
    "category_name",
    "category_code",
    "announcementTime",
    "title",
    "pdf_url",
    "pdf_path",
    "txt_path",
    "pages",
    "text_len",
    "status",
    "error",
    "updated_at",
]


def load_existing_manifest(manifest_path: str) -> Dict[str, Dict[str, Any]]:
    """
    Return a dict: announcementId -> row dict
    Only loads if file exists.
    """
    if not os.path.exists(manifest_path):
        return {}
    try:
        df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
        out: Dict[str, Dict[str, Any]] = {}
        for _, r in df.iterrows():
            aid = str(r.get("announcementId", "")).strip()
            if aid:
                out[aid] = r.to_dict()
        return out
    except Exception:
        # If manifest corrupted, we do NOT crash; we just ignore resume from manifest.
        return {}


def write_manifest_csv(manifest_path: str, rows: List[Dict[str, Any]]) -> None:
    """
    Write full manifest (overwrite) in a stable column order.
    """
    df = pd.DataFrame(rows)
    for c in MANIFEST_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    df = df[MANIFEST_COLUMNS]
    df.to_csv(manifest_path, index=False, encoding="utf-8-sig")


# ============================================================
# PDF -> Text extractors
# ============================================================

def extract_text_pdfplumber(pdf_path: str, add_page_separators: bool = True) -> Tuple[str, int]:
    if not PDFPLUMBER_OK:
        raise RuntimeError("pdfplumber not installed")
    texts: List[str] = []
    pages = 0
    with pdfplumber.open(pdf_path) as pdf:
        pages = len(pdf.pages)
        for i, page in enumerate(pdf.pages, start=1):
            t = page.extract_text() or ""
            if add_page_separators:
                texts.append(f"\n\n===== PAGE {i} / {pages} =====\n\n")
            texts.append(t)
    out = "\n".join(texts)
    return out, pages


def extract_text_pypdf2(pdf_path: str, add_page_separators: bool = True) -> Tuple[str, int]:
    if not PYPDF2_OK:
        raise RuntimeError("PyPDF2 not installed")
    reader = PdfReader(pdf_path)
    pages = len(reader.pages)
    texts: List[str] = []
    for i, page in enumerate(reader.pages, start=1):
        t = page.extract_text() or ""
        if add_page_separators:
            texts.append(f"\n\n===== PAGE {i} / {pages} =====\n\n")
        texts.append(t)
    return "\n".join(texts), pages


def extract_text_pdfminer(pdf_path: str) -> Tuple[str, int]:
    if not PDFMINER_OK:
        raise RuntimeError("pdfminer.six not installed")
    # pdfminer doesn't give page count cheaply; estimate via pdfplumber if available, else 0.
    pages = 0
    if PDFPLUMBER_OK:
        try:
            with pdfplumber.open(pdf_path) as pdf:
                pages = len(pdf.pages)
        except Exception:
            pages = 0
    text = pdfminer_extract_text(pdf_path) or ""
    return text, pages


def extract_text_any(pdf_path: str, add_page_separators: bool = True) -> Tuple[str, int, str]:
    """
    Returns: text, pages, extractor_used
    """
    last_err = None

    # 1) pdfplumber
    try:
        text, pages = extract_text_pdfplumber(pdf_path, add_page_separators=add_page_separators)
        return text, pages, "pdfplumber"
    except Exception as e:
        last_err = e

    # 2) PyPDF2
    try:
        text, pages = extract_text_pypdf2(pdf_path, add_page_separators=add_page_separators)
        return text, pages, "pypdf2"
    except Exception as e:
        last_err = e

    # 3) pdfminer
    try:
        text, pages = extract_text_pdfminer(pdf_path)
        return text, pages, "pdfminer"
    except Exception as e:
        last_err = e

    raise RuntimeError(f"All extractors failed: {last_err}")


# ============================================================
# Downloader
# ============================================================

class Downloader:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def _session(self) -> requests.Session:
        s = requests.Session()
        # Light retry-friendly adapter (requests itself doesn't auto-retry POST, but we do manual)
        adapter = requests.adapters.HTTPAdapter(pool_connections=50, pool_maxsize=50, max_retries=0)
        s.mount("http://", adapter)
        s.mount("https://", adapter)
        return s

    def download_pdf(self, url: str, out_path: str) -> None:
        """
        Download a PDF with retries.
        Writes atomically: temp -> final.
        """
        headers = {
            "User-Agent": self.cfg.user_agent,
            "Referer": self.cfg.referer,
            "Accept": "*/*",
            "Connection": "keep-alive",
        }

        tmp_path = out_path + ".part"
        _safe_mkdir(os.path.dirname(out_path))

        if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
            return

        sess = self._session()
        last_err: Optional[Exception] = None

        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                resp = sess.get(url, headers=headers, timeout=self.cfg.timeout, stream=True)
                resp.raise_for_status()

                content = resp.content
                if not _is_pdf_bytes(content):
                    # Some servers may gzip or return HTML on rate limit
                    raise RuntimeError(f"Not a PDF response. First 32 bytes: {content[:32]!r}")

                with open(tmp_path, "wb") as f:
                    f.write(content)

                # sanity: size
                if os.path.getsize(tmp_path) < 1024:
                    raise RuntimeError("Downloaded PDF too small (<1KB).")

                os.replace(tmp_path, out_path)
                return

            except Exception as e:
                last_err = e
                # backoff
                sleep_s = (self.cfg.backoff_base ** (attempt - 1)) + random.random() * self.cfg.jitter
                time.sleep(min(sleep_s, 15.0))
                continue
            finally:
                try:
                    resp.close()  # type: ignore
                except Exception:
                    pass

        # cleanup
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        raise RuntimeError(f"Download failed after {self.cfg.max_retries} retries: {last_err}")


# ============================================================
# Core processor
# ============================================================

def build_paths(cfg: Config, row: Dict[str, Any]) -> Tuple[str, str]:
    """
    Returns: pdf_path, txt_path (absolute paths)
    Folder policy:
        ../text_data/pdf/{category_code}/{code}/{announcementId}.pdf
        ../text_data/txt/{category_code}/{code}/{announcementId}.txt
    """
    out_root = _output_root(cfg)
    code = str(row.get("code", "")).strip()
    cat_code = str(row.get("category_code", "")).strip()
    aid = str(row.get("announcementId", "")).strip()

    # safety fallbacks
    code = code if re.fullmatch(r"\d{6}", code) else (code or "UNKNOWN")
    cat_code = cat_code if cat_code else "UNKNOWN_CAT"
    aid = aid if aid else _hash_url(str(row.get("pdf_url", "")))

    pdf_path = os.path.join(out_root, cfg.pdf_subdir, cat_code, code, f"{aid}.pdf")
    txt_path = os.path.join(out_root, cfg.txt_subdir, cat_code, code, f"{aid}.txt")
    return pdf_path, txt_path


def should_skip(existing: Dict[str, Dict[str, Any]], aid: str, pdf_path: str, txt_path: str) -> bool:
    """
    Skip if we already have successful status OR txt exists.
    """
    if aid in existing:
        st = (existing[aid].get("status") or "").lower()
        if st == "success" and os.path.exists(txt_path) and os.path.getsize(txt_path) > 10:
            return True
    # even if manifest missing, if txt exists assume done
    if os.path.exists(txt_path) and os.path.getsize(txt_path) > 10:
        return True
    return False


def process_one(cfg: Config, downloader: Downloader, existing: Dict[str, Dict[str, Any]], row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Process one announcement row:
    - download pdf
    - extract text
    - write txt
    - return manifest row dict (updated)
    """
    aid = str(row.get("announcementId", "")).strip()
    code = str(row.get("code", "")).strip()
    secName = str(row.get("secName", "")).strip()
    category_name = str(row.get("category_name", "")).strip()
    category_code = str(row.get("category_code", "")).strip()
    ann_time = _norm_date(row.get("announcementTime", ""))
    title = str(row.get("title", "")).strip()
    pdf_url = str(row.get("pdf_url", "")).strip()

    pdf_path, txt_path = build_paths(cfg, row)

    base_out = {
        "announcementId": aid,
        "code": code,
        "secName": secName,
        "category_name": category_name,
        "category_code": category_code,
        "announcementTime": ann_time,
        "title": title,
        "pdf_url": pdf_url,
        "pdf_path": pdf_path,
        "txt_path": txt_path,
        "pages": "",
        "text_len": "",
        "status": "",
        "error": "",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if not aid or not pdf_url:
        base_out["status"] = "BAD_META"
        base_out["error"] = "Missing announcementId or pdf_url"
        return base_out

    # resume
    if should_skip(existing, aid, pdf_path, txt_path):
        # keep previous info if present
        prev = existing.get(aid, {})
        base_out["status"] = prev.get("status", "success") or "success"
        base_out["pages"] = prev.get("pages", "")
        base_out["text_len"] = prev.get("text_len", "")
        base_out["error"] = prev.get("error", "")
        return base_out

    # 1) download
    try:
        downloader.download_pdf(pdf_url, pdf_path)
    except Exception as e:
        base_out["status"] = "DOWNLOAD_FAIL"
        base_out["error"] = str(e)
        return base_out

    # 2) extract
    try:
        text, pages, extractor = extract_text_any(pdf_path, add_page_separators=cfg.add_page_separators)
        text = _clean_text_basic(text)
        text_len = len(text)

        _safe_mkdir(os.path.dirname(txt_path))
        tmp_txt = txt_path + ".part"
        with open(tmp_txt, "w", encoding="utf-8") as f:
            # header helps later debugging; minimal but useful
            f.write(f"[announcementId]={aid}\n")
            f.write(f"[code]={code}\n")
            f.write(f"[secName]={secName}\n")
            f.write(f"[category]={category_name} ({category_code})\n")
            f.write(f"[announcementTime]={ann_time}\n")
            f.write(f"[title]={title}\n")
            f.write(f"[extractor]={extractor}\n")
            f.write("\n")
            f.write(text)

        os.replace(tmp_txt, txt_path)

        base_out["pages"] = str(pages)
        base_out["text_len"] = str(text_len)
        if text_len < cfg.low_text_threshold:
            base_out["status"] = "LOW_TEXT"
            base_out["error"] = f"text_len<{cfg.low_text_threshold}"
        else:
            base_out["status"] = "success"
        return base_out

    except Exception as e:
        base_out["status"] = "EXTRACT_FAIL"
        base_out["error"] = f"{e}"
        # keep pdf for later OCR
        return base_out


# ============================================================
# Main
# ============================================================

def main():
    cfg = Config()

    # Output dirs
    out_root = _output_root(cfg)
    pdf_root = os.path.join(out_root, cfg.pdf_subdir)
    txt_root = os.path.join(out_root, cfg.txt_subdir)
    man_root = os.path.join(out_root, cfg.manifest_subdir)
    _safe_mkdir(pdf_root)
    _safe_mkdir(txt_root)
    _safe_mkdir(man_root)

    manifest_path = os.path.join(man_root, cfg.manifest_filename)

    print(f"[INFO] Script dir: {_script_dir()}")
    print(f"[INFO] Output root (one level above): {out_root}")
    print(f"[INFO] Manifest path: {manifest_path}")
    print(f"[INFO] Loading meta CSV: {cfg.meta_csv}")

    if not os.path.exists(cfg.meta_csv):
        raise FileNotFoundError(f"meta_csv not found: {cfg.meta_csv}")

    # Load meta
    df = pd.read_csv(cfg.meta_csv, dtype=str, keep_default_na=False)

    # Normalize expected columns (be tolerant)
    # We expect at least: announcementId, code, category_code/name, title, announcementTime, pdf_url
    col_map = {}
    for c in df.columns:
        cc = c.strip()
        col_map[cc] = cc

    required = ["announcementId", "code", "category_code", "category_name", "title", "announcementTime", "pdf_url"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"meta_csv missing required columns: {missing}. Got columns={list(df.columns)}")

    # Optional filters
    if cfg.filter_codes:
        keep = set(cfg.filter_codes)
        df = df[df["code"].isin(keep)].copy()

    if cfg.filter_category_codes:
        keep = set(cfg.filter_category_codes)
        df = df[df["category_code"].isin(keep)].copy()

    # Drop rows without pdf_url/announcementId
    df = df[(df["announcementId"].astype(str).str.len() > 0) & (df["pdf_url"].astype(str).str.len() > 0)].copy()

    # Load manifest for resume
    existing = load_existing_manifest(manifest_path)
    if existing:
        print(f"[INFO] Resume mode: loaded {len(existing)} existing rows from manifest.")

    # Build tasks
    rows = df.to_dict(orient="records")
    total = len(rows)
    print(f"[INFO] Total tasks: {total} (after filters)")

    downloader = Downloader(cfg)

    results: List[Dict[str, Any]] = []
    # We will update existing dict with new rows; at end write full manifest.
    merged_manifest: Dict[str, Dict[str, Any]] = dict(existing)

    ok = 0
    low = 0
    fail = 0
    skip = 0

    t0 = time.time()

    with ThreadPoolExecutor(max_workers=cfg.max_workers) as ex:
        futs = [ex.submit(process_one, cfg, downloader, existing, r) for r in rows]

        for i, fut in enumerate(as_completed(futs), start=1):
            try:
                out = fut.result()
            except Exception as e:
                out = {
                    "announcementId": "",
                    "status": "INTERNAL_FAIL",
                    "error": str(e),
                    "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                }

            aid = str(out.get("announcementId", "")).strip()

            # classify counters
            st = (out.get("status") or "").lower()
            if st == "success":
                ok += 1
            elif st == "low_text":
                low += 1
            elif st in ("download_fail", "extract_fail", "bad_meta", "internal_fail"):
                fail += 1
            else:
                # skip/resume -> treated as success-like
                if st == "success":
                    ok += 1

            # detect skip (heuristic): status success but already existed and no new change
            if aid and aid in existing and (out.get("status") or "").lower() == (existing[aid].get("status") or "").lower():
                # also ensure txt exists
                tp = out.get("txt_path", "")
                if tp and os.path.exists(tp):
                    skip += 1

            if aid:
                merged_manifest[aid] = out

            if i % 200 == 0 or i == total:
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                print(
                    f"[PROGRESS] {i}/{total} done | ok={ok} low={low} fail={fail} skip≈{skip} | {rate:.2f} tasks/s"
                )

    # Write manifest
    final_rows = list(merged_manifest.values())
    # stable sorting helps diffs
    def _sort_key(r: Dict[str, Any]) -> Tuple[str, str]:
        return (str(r.get("code", "")), str(r.get("announcementTime", "")))

    final_rows.sort(key=_sort_key)
    write_manifest_csv(manifest_path, final_rows)

    elapsed = time.time() - t0
    print("\n[DONE]")
    print(f"Output root: {out_root}")
    print(f"PDF dir: {pdf_root}")
    print(f"TXT dir: {txt_root}")
    print(f"Manifest: {manifest_path}")
    print(f"Tasks processed: {total}")
    print(f"Success: {ok}")
    print(f"Low-text: {low}")
    print(f"Fail: {fail}")
    print(f"Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()