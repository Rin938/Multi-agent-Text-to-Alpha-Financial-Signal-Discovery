#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
CNINFO report link crawler (refactored for STAR Market / 科创板 Stage2)

Goal:
- For a given stock list (80 codes), disclosure window, categories, and plate=shkcp,
  crawl cninfo announcements metadata and output a clean CSV (one row per PDF announcement).

What this script does:
1) Load stock codes from stock_list.csv (one 6-digit code per row).
2) Download cninfo code->orgId mapping from:
     http://www.cninfo.com.cn/new/data/szse_stock.json
   Build stock param as "code,orgId".
3) For each stock x category x 30-day date chunk:
   POST http://www.cninfo.com.cn/new/hisAnnouncement/query
   Parse announcements, keep only PDF adjunctUrl, write metadata rows to CSV.
4) De-duplicate by announcementId (primary). Supports resume:
   if output CSV exists, it loads existing announcementId to avoid duplicates.

Notes:
- cninfo endpoint is sensitive to headers; we align with the working cURL you captured.
- plate is fixed to 'shkcp' (上海科创板).
- column is fixed to 'szse' (as per the page behavior you observed).
"""

from __future__ import annotations

import csv
import os
import re
import sys
import time
import json
import math
import random
import datetime as dt
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import requests


# -----------------------------
# Config
# -----------------------------

@dataclass
class CrawlerConfig:
    # Input
    stock_list_csv: str = "stock_list.csv"  # one 6-digit code per row (e.g., 688213)
    start_date: str = "2022-01-01"
    end_date: str = "2025-06-30"

    # cninfo params
    column: str = "szse"     # as per your captured request
    tab_name: str = "fulltext"
    plate: str = "shkcp"     # "上海科创板"
    page_size: int = 30
    chunk_days: int = 30     # date chunk length

    # Output
    output_csv: str = "cninfo_meta_kc50_2022-01-01_2025-06-30.csv"

    # Networking / politeness
    timeout_sec: int = 20
    max_retries: int = 5
    sleep_sec: float = 0.35          # base sleep between requests
    jitter_sec: float = 0.25         # random jitter to avoid periodicity
    backoff_base: float = 1.6        # exponential backoff factor

    # Filtering
    pdf_only: bool = True            # you said PDFs are structured, so default True

    # If you want to further filter titles later, do it in text stage; keep crawler "lossless" by default.
    # You can still add lightweight filters here if needed.
    title_exclude_keywords: Tuple[str, ...] = (
        # Examples (optional). Keep minimal to avoid accidental misses.
        # "英文版", "摘要", "取消",
    )

    # Category mapping you provided (key: human name, value: cninfo code)
    categories: Dict[str, str] = None  # filled in __post_init__


    def __post_init__(self) -> None:
        if self.categories is None:
            self.categories = {
                "年报": "category_ndbg_szsh",
                "半年报": "category_bndbg_szsh",
                "一季报": "category_yjdbg_szsh",
                "三季报": "category_sjdbg_szsh",
                "业绩预告": "category_yjygjxz_szsh",
                "董事会": "category_dshgg_szsh",
                "股东大会": "category_gddh_szsh",
                "股权激励": "category_gqjl_szsh",
                "增发": "category_zf_szsh",
                "解禁": "category_jj_szsh",
                "风险提示": "category_fxts_szsh",
                "特别处理和退市": "category_tbclts_szsh",
            }


# -----------------------------
# Utilities
# -----------------------------

def parse_date(s: str) -> dt.date:
    return dt.datetime.strptime(s, "%Y-%m-%d").date()


def daterange_chunks(start: dt.date, end: dt.date, chunk_days: int) -> List[Tuple[dt.date, dt.date]]:
    """
    Split [start, end] into chunks with inclusive endpoints.
    Example chunk_days=30 => (start..start+29), next starts +30, etc.
    """
    if end < start:
        raise ValueError(f"end_date {end} < start_date {start}")

    chunks: List[Tuple[dt.date, dt.date]] = []
    cur = start
    delta = dt.timedelta(days=chunk_days - 1)
    step = dt.timedelta(days=chunk_days)
    while cur <= end:
        chunk_end = min(end, cur + delta)
        chunks.append((cur, chunk_end))
        cur = cur + step
    return chunks


def normalize_code(x: str) -> Optional[str]:
    """
    Accepts variants:
      "688213", "688213.SH", "688213.SH.xlsx", "688213.xlsx", etc.
    Returns 6-digit code or None.
    """
    if x is None:
        return None
    s = str(x).strip()
    if not s:
        return None

    # remove common suffixes
    s = re.sub(r"\.xlsx$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\.csv$", "", s, flags=re.IGNORECASE)

    # keep only digits, but prefer first 6-digit block
    m = re.search(r"(\d{6})", s)
    if not m:
        return None
    return m.group(1)


def build_pdf_url(adjunct_url: str) -> str:
    # cninfo static host
    return "http://static.cninfo.com.cn/" + adjunct_url.lstrip("/")


def safe_sleep(base: float, jitter: float) -> None:
    time.sleep(base + random.random() * jitter)


# -----------------------------
# CNINFO Clients
# -----------------------------

class CNINFOClient:
    def __init__(self, config: CrawlerConfig) -> None:
        self.config = config
        self.session = requests.Session()

        # Align headers with your successful cURL
        self.session.headers.update({
            "Accept": "*/*",
            "Accept-Language": "en,zh-CN;q=0.9,zh;q=0.8",
            "Connection": "keep-alive",
            "Origin": "http://www.cninfo.com.cn",
            "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search&lastPage=index",
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36",
            "X-Requested-With": "XMLHttpRequest",
        })

    def _request_with_retry(self, method: str, url: str, **kwargs) -> requests.Response:
        last_err: Optional[Exception] = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                resp = self.session.request(method, url, timeout=self.config.timeout_sec, **kwargs)
                # cninfo sometimes returns 200 with empty/HTML; still try parse later
                if resp.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {resp.status_code}")
                return resp
            except Exception as e:
                last_err = e
                # backoff
                wait = (self.config.backoff_base ** (attempt - 1)) * self.config.sleep_sec
                wait = min(wait, 8.0)  # cap
                time.sleep(wait + random.random() * self.config.jitter_sec)
        raise RuntimeError(f"Request failed after retries: {last_err}") from last_err

    def fetch_orgid_map(self) -> Dict[str, str]:
        """
        Download code->orgId mapping from cninfo JSON.
        Verified by you: 688213 exists and has orgId=9900048605.
        """
        url = "http://www.cninfo.com.cn/new/data/szse_stock.json"
        resp = self._request_with_retry("GET", url)
        try:
            data = resp.json()
        except Exception:
            # sometimes response could be text; fallback
            data = json.loads(resp.text)

        # Common structure used by public implementations: {"stockList":[{code, orgId, ...}, ...]}
        stock_list = data.get("stockList")
        if not isinstance(stock_list, list):
            raise ValueError("Unexpected szse_stock.json format: missing 'stockList' list")

        m: Dict[str, str] = {}
        for item in stock_list:
            if not isinstance(item, dict):
                continue
            code = item.get("code")
            orgid = item.get("orgId")
            if isinstance(code, str) and isinstance(orgid, str) and re.fullmatch(r"\d{6}", code) and orgid.strip():
                m[code] = orgid.strip()
        if not m:
            raise ValueError("orgId map is empty; cninfo JSON format may have changed")
        return m

    def query_announcements(
        self,
        stock_code: str,
        org_id: str,
        category_code: str,
        date_start: dt.date,
        date_end: dt.date,
        page_num: int,
    ) -> Dict:
        """
        POST /new/hisAnnouncement/query with form-urlencoded body.
        """
        url = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
        se_date = f"{date_start.strftime('%Y-%m-%d')}~{date_end.strftime('%Y-%m-%d')}"
        stock_param = f"{stock_code},{org_id}"

        form = {
            "pageNum": str(page_num),
            "pageSize": str(self.config.page_size),
            "column": self.config.column,
            "tabName": self.config.tab_name,
            "plate": self.config.plate,
            "stock": stock_param,
            "searchkey": "",
            "secid": "",
            "category": category_code,
            "trade": "",
            "seDate": se_date,
            "sortName": "",
            "sortType": "",
            # IMPORTANT: cninfo uses this exact key casing in the request you captured
            "isHLtitle": "true",
        }

        headers = {
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        }

        resp = self._request_with_retry("POST", url, data=form, headers=headers)
        # Be lenient: sometimes json parsing fails due to odd content
        try:
            return resp.json()
        except Exception:
            return json.loads(resp.text)


# -----------------------------
# CSV IO / Dedup
# -----------------------------

CSV_FIELDS = [
    "code",
    "orgId",
    "stock",             # "code,orgId"
    "secName",
    "category_name",
    "category_code",
    "announcementId",
    "announcementTime",
    "title",
    "adjunctUrl",
    "pdf_url",
    "plate",
    "seDate_chunk",
]


def load_existing_ids(output_csv: str) -> set:
    seen = set()
    if not os.path.exists(output_csv):
        return seen
    with open(output_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if "announcementId" not in (reader.fieldnames or []):
            return seen
        for row in reader:
            aid = (row.get("announcementId") or "").strip()
            if aid:
                seen.add(aid)
    return seen


def write_rows(output_csv: str, rows: List[Dict], write_header_if_new: bool) -> None:
    file_exists = os.path.exists(output_csv)
    need_header = write_header_if_new and (not file_exists or os.path.getsize(output_csv) == 0)

    with open(output_csv, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if need_header:
            writer.writeheader()
        writer.writerows(rows)


# -----------------------------
# Main crawler
# -----------------------------

class ReportLinkCrawler:
    def __init__(self, config: CrawlerConfig) -> None:
        self.cfg = config
        self.client = CNINFOClient(config)

    def load_stock_codes(self) -> List[str]:
        if not os.path.exists(self.cfg.stock_list_csv):
            raise FileNotFoundError(f"stock_list_csv not found: {self.cfg.stock_list_csv}")

        codes: List[str] = []
        with open(self.cfg.stock_list_csv, "r", encoding="utf-8-sig", newline="") as f:
            # Accept flexible CSV: could be one column without header, or with header.
            sample = f.read(4096)
            f.seek(0)
            has_comma = "," in sample

            if has_comma:
                # try csv reader
                reader = csv.reader(f)
                for row in reader:
                    if not row:
                        continue
                    code = normalize_code(row[0])
                    if code:
                        codes.append(code)
            else:
                for line in f:
                    code = normalize_code(line)
                    if code:
                        codes.append(code)

        # dedupe preserve order
        seen = set()
        uniq = []
        for c in codes:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        if not uniq:
            raise ValueError(f"No valid stock codes found in {self.cfg.stock_list_csv}")
        return uniq

    def _title_excluded(self, title: str) -> bool:
        if not self.cfg.title_exclude_keywords:
            return False
        t = title or ""
        return any(k in t for k in self.cfg.title_exclude_keywords)

    def _parse_announcements(
        self,
        stock_code: str,
        org_id: str,
        category_name: str,
        category_code: str,
        se_chunk: str,
        data: Dict,
    ) -> List[Dict]:
        anns = data.get("announcements") or []
        if not isinstance(anns, list):
            return []

        out: List[Dict] = []
        for a in anns:
            if not isinstance(a, dict):
                continue

            adjunct_url = a.get("adjunctUrl") or ""
            if self.cfg.pdf_only:
                if not isinstance(adjunct_url, str) or not adjunct_url.lower().endswith(".pdf"):
                    continue

            title = a.get("announcementTitle") or a.get("title") or ""
            if self._title_excluded(title):
                continue

            aid = str(a.get("announcementId") or "").strip()
            atime = str(a.get("announcementTime") or "").strip()
            sec_name = str(a.get("secName") or "").strip()

            pdf_url = build_pdf_url(adjunct_url) if adjunct_url else ""

            out.append({
                "code": stock_code,
                "orgId": org_id,
                "stock": f"{stock_code},{org_id}",
                "secName": sec_name,
                "category_name": category_name,
                "category_code": category_code,
                "announcementId": aid,
                "announcementTime": atime,
                "title": title,
                "adjunctUrl": adjunct_url,
                "pdf_url": pdf_url,
                "plate": self.cfg.plate,
                "seDate_chunk": se_chunk,
            })
        return out

    def run(self) -> None:
        start = parse_date(self.cfg.start_date)
        end = parse_date(self.cfg.end_date)
        chunks = daterange_chunks(start, end, self.cfg.chunk_days)

        print(f"[INFO] Loading stock codes from: {self.cfg.stock_list_csv}")
        codes = self.load_stock_codes()
        print(f"[INFO] Loaded {len(codes)} unique stock codes.")

        print("[INFO] Fetching cninfo code->orgId map...")
        org_map = self.client.fetch_orgid_map()
        print(f"[INFO] orgId map size = {len(org_map)}")

        # Filter out missing orgId
        resolved: List[Tuple[str, str]] = []
        missing: List[str] = []
        for c in codes:
            oid = org_map.get(c)
            if not oid:
                missing.append(c)
            else:
                resolved.append((c, oid))

        if missing:
            print(f"[WARN] {len(missing)} codes missing orgId in szse_stock.json. Example: {missing[:10]}")
        print(f"[INFO] Resolved {len(resolved)} stocks with orgId.")

        # Dedup resume
        seen_ids = load_existing_ids(self.cfg.output_csv)
        if seen_ids:
            print(f"[INFO] Resume mode: loaded {len(seen_ids)} existing announcementId from output.")

        total_written = 0
        total_seen = 0

        for idx, (code, org_id) in enumerate(resolved, start=1):
            print(f"\n[INFO] ({idx}/{len(resolved)}) Stock {code} orgId={org_id}")
            for cat_name, cat_code in self.cfg.categories.items():
                # You can comment out unwanted categories here if you want to start smaller.
                print(f"  [CAT] {cat_name} ({cat_code})")

                for (ds, de) in chunks:
                    se_chunk = f"{ds.strftime('%Y-%m-%d')}~{de.strftime('%Y-%m-%d')}"
                    # Page 1 to get total pages
                    safe_sleep(self.cfg.sleep_sec, self.cfg.jitter_sec)
                    data1 = self.client.query_announcements(
                        stock_code=code,
                        org_id=org_id,
                        category_code=cat_code,
                        date_start=ds,
                        date_end=de,
                        page_num=1,
                    )

                    total = data1.get("totalRecordNum")
                    try:
                        total_num = int(total) if total is not None else 0
                    except Exception:
                        total_num = 0

                    if total_num <= 0:
                        continue

                    # total pages
                    total_pages = int(math.ceil(total_num / float(self.cfg.page_size)))
                    total_pages = max(total_pages, 1)

                    # process page 1
                    rows = self._parse_announcements(code, org_id, cat_name, cat_code, se_chunk, data1)
                    filtered_rows = []
                    for r in rows:
                        aid = r.get("announcementId", "").strip()
                        total_seen += 1
                        if aid and aid in seen_ids:
                            continue
                        if aid:
                            seen_ids.add(aid)
                        filtered_rows.append(r)

                    if filtered_rows:
                        write_rows(self.cfg.output_csv, filtered_rows, write_header_if_new=True)
                        total_written += len(filtered_rows)

                    # remaining pages
                    if total_pages > 1:
                        for p in range(2, total_pages + 1):
                            safe_sleep(self.cfg.sleep_sec, self.cfg.jitter_sec)
                            dp = self.client.query_announcements(
                                stock_code=code,
                                org_id=org_id,
                                category_code=cat_code,
                                date_start=ds,
                                date_end=de,
                                page_num=p,
                            )
                            rows_p = self._parse_announcements(code, org_id, cat_name, cat_code, se_chunk, dp)
                            filtered_p = []
                            for r in rows_p:
                                aid = r.get("announcementId", "").strip()
                                total_seen += 1
                                if aid and aid in seen_ids:
                                    continue
                                if aid:
                                    seen_ids.add(aid)
                                filtered_p.append(r)

                            if filtered_p:
                                write_rows(self.cfg.output_csv, filtered_p, write_header_if_new=True)
                                total_written += len(filtered_p)

                    # light progress line
                    print(f"    [OK] {se_chunk} total={total_num} pages={total_pages} written+={len(filtered_rows)}")

            print(f"[INFO] Stock {code} done. cumulative_written={total_written}")

        print("\n[DONE]")
        print(f"Output CSV: {self.cfg.output_csv}")
        print(f"Total rows written (deduped): {total_written}")
        print(f"Total announcements processed (pre-dedup, pdf-filtered): {total_seen}")


def main() -> None:
    cfg = CrawlerConfig(
        stock_list_csv="stock_list.csv",  # adjust if needed
        start_date="2022-01-01",
        end_date="2025-06-30",
        plate="shkcp",
        chunk_days=30,
        output_csv="cninfo_meta_kc50_2022-01-01_2025-06-30.csv",
        pdf_only=True,
    )

    crawler = ReportLinkCrawler(cfg)
    crawler.run()


if __name__ == "__main__":
    main()