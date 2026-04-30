# src/stage2/config.py

from pathlib import Path

# =========================================================
# Project paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
TEXT_DATA_DIR = PROJECT_ROOT / "text_data"

STAGE2_DATA_DIR = DATA_DIR / "stage2"
STAGE2_DATA_DIR.mkdir(parents=True, exist_ok=True)

RAW_META_PATH = DATA_DIR / "cninfo_meta_kc50_2022-01-01_2025-06-30.csv"
CONVERSION_MANIFEST_PATH = TEXT_DATA_DIR / "manifests" / "conversion_manifest.csv"

# Stage1 panel used only for trading calendar alignment
STAGE1_SIGNALS_PATH = DATA_DIR / "processed" / "signals_fund.parquet"

DOCUMENT_MASTER_PATH = STAGE2_DATA_DIR / "document_master.parquet"

# =========================================================
# Core column names
# =========================================================

COL_ANN_ID = "announcement_id"
COL_CODE = "code"
COL_STOCK_ID = "stock_id"
COL_SEC_NAME = "sec_name"

COL_CATEGORY_CODE = "category_code"
COL_CATEGORY_NAME = "category_name"
COL_DOC_TYPE = "doc_type"
COL_DOC_GROUP = "doc_group"

COL_ANNOUNCEMENT_TIME = "announcement_time"
COL_ANNOUNCE_DATE = "announce_date"
COL_EFFECTIVE_DATE = "effective_date"

COL_TITLE = "title"

COL_PDF_PATH = "pdf_path"
COL_TXT_PATH = "txt_path"
COL_PAGES = "pages"
COL_TEXT_LEN = "text_len"

COL_STATUS = "status"
COL_ERROR = "error"
COL_IS_LOW_TEXT = "is_low_text"

# =========================================================
# Output column order for document_master
# =========================================================

DOCUMENT_MASTER_COLUMNS = [
    COL_ANN_ID,
    COL_STOCK_ID,
    COL_CODE,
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
]

# =========================================================
# Category mappings
# =========================================================

CATEGORY_CODE_TO_DOC_TYPE = {
    "category_ndbg_szsh": "annual_report",
    "category_bndbg_szsh": "semiannual_report",
    "category_yjdbg_szsh": "q1_report",
    "category_sjdbg_szsh": "q3_report",
    "category_yjygjxz_szsh": "earnings_preannouncement",
    "category_dshgg_szsh": "board_resolution",
    "category_gddh_szsh": "shareholder_meeting",
    "category_gqjl_szsh": "equity_incentive",
    "category_zf_szsh": "seasoned_offering",
    "category_jj_szsh": "unlock_event",
    "category_fxts_szsh": "risk_warning",
    "category_tbclts_szsh": "special_treatment_delisting",
}

DOC_TYPE_TO_GROUP = {
    "annual_report": "report",
    "semiannual_report": "report",
    "q1_report": "report",
    "q3_report": "report",
    "earnings_preannouncement": "report",

    "equity_incentive": "event",
    "seasoned_offering": "event",
    "unlock_event": "event",
    "risk_warning": "event",
    "special_treatment_delisting": "event",

    "board_resolution": "governance",
    "shareholder_meeting": "governance",
}

# Optional Chinese name normalization for readability
CATEGORY_CODE_TO_CN = {
    "category_ndbg_szsh": "年报",
    "category_bndbg_szsh": "半年报",
    "category_yjdbg_szsh": "一季报",
    "category_sjdbg_szsh": "三季报",
    "category_yjygjxz_szsh": "业绩预告",
    "category_dshgg_szsh": "董事会",
    "category_gddh_szsh": "股东大会",
    "category_gqjl_szsh": "股权激励",
    "category_zf_szsh": "增发",
    "category_jj_szsh": "解禁",
    "category_fxts_szsh": "风险提示",
    "category_tbclts_szsh": "特别处理和退市",
}

# =========================================================
# Status values
# =========================================================

STATUS_SUCCESS = "SUCCESS"
STATUS_LOW_TEXT = "LOW_TEXT"
STATUS_EXTRACT_FAIL = "EXTRACT_FAIL"
STATUS_DOWNLOAD_FAIL = "DOWNLOAD_FAIL"

VALID_ANALYSIS_STATUSES = {
    STATUS_SUCCESS,
    STATUS_LOW_TEXT,
}

# =========================================================
# Stage2 rules
# =========================================================

# T+1 rule: every announcement becomes effective on the next trading day
USE_NEXT_TRADING_DAY_AS_EFFECTIVE_DATE = True

# Low text documents are retained but flagged
LOW_TEXT_STATUSES = {STATUS_LOW_TEXT}

# Current universe is STAR / Shanghai Sci-Tech board only
DEFAULT_EXCHANGE_SUFFIX = ".SH"