# src/stage2/analysis/text_preprocess.py

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple


PREPROCESS_VERSION = "stage2_text_preprocess_v2"


# ============================================================
# Data containers
# ============================================================

@dataclass
class PreprocessResult:
    raw_text: str
    processed_text: str
    source_text_len: int
    processed_text_len: int
    selected_sections: List[str] = field(default_factory=list)
    removed_patterns: List[str] = field(default_factory=list)
    extraction_notes: Optional[str] = None


# ============================================================
# Section / pattern config
# ============================================================

REPORT_SECTION_PATTERNS = [
    (
        "management_discussion",
        [
            r"管理层讨论与分析",
            r"经营情况讨论与分析",
            r"经营情况的讨论与分析",
            r"董事会报告",
        ],
    ),
    (
        "financial_highlights",
        [
            r"主要会计数据和财务指标",
            r"主要财务数据",
            r"财务摘要",
            r"会计数据和财务指标",
            r"主要会计数据",
        ],
    ),
    (
        "business_overview",
        [
            r"报告期内公司所处行业情况",
            r"报告期内公司从事的业务情况",
            r"主营业务分析",
            r"主要业务",
            r"核心竞争力分析",
        ],
    ),
    (
        "rd_innovation",
        [
            r"研发投入",
            r"研发人员情况",
            r"研发项目",
            r"知识产权",
            r"核心技术",
            r"技术创新",
        ],
    ),
    (
        "risk_factors",
        [
            r"可能面对的风险",
            r"风险因素",
            r"重大风险提示",
            r"公司面临的风险",
        ],
    ),
    (
        "important_events",
        [
            r"重大事项",
            r"重要事项",
        ],
    ),
]

EXPORT_HEADER_PATTERNS = [
    r"^\[announcementId\]=.*$",
    r"^\[code\]=.*$",
    r"^\[secName\]=.*$",
    r"^\[category\]=.*$",
    r"^\[announcementTime\]=.*$",
    r"^\[title\]=.*$",
    r"^\[extractor\]=.*$",
]

PAGE_MARKER_PATTERNS = [
    r"=+\s*PAGE\s+\d+\s*/\s*\d+\s*=+",
    r"第\s*\d+\s*页\s*共\s*\d+\s*页",
    r"第\s*\d+\s*页",
    r"Page\s*\d+\s*of\s*\d+",
    r"-\s*\d+\s*-",
]

BOILERPLATE_PATTERNS = [
    r"本公司董事会及全体董事保证本公告内容不存在任何虚假记载.*?承担法律责任。",
    r"本公司及董事会全体成员保证信息披露的内容真实、准确、完整.*?承担个别及连带责任。",
    r"本公司监事会及全体监事保证.*?承担法律责任。",
    r"本公司不存在任何虚假记载.*?承担法律责任。",
    r"特此公告。",
    r"公告编号[:：]?\s*[A-Za-z0-9\-_]+",
    r"证券代码[:：]?\s*\d{6}",
    r"证券简称[:：]?\s*[\u4e00-\u9fa5A-Za-z0-9]+",
    r"法定代表人[:：].*",
]

LOW_INFO_LINE_PATTERNS = [
    r"^目\s*录$",
    r"^释\s*义$",
    r"^备查文件目录$",
    r"^会议召开时间[:：].*$",
    r"^会议召开地点[:：].*$",
    r"^会议召开方式[:：].*$",
    r"^网络投票.*$",
    r"^股东大会召集人[:：].*$",
    r"^律师事务所[:：].*$",
    r"^审议结果[:：].*$",
    r"^出席会议的股东.*$",
    r"^会议主持人[:：].*$",
]

REPORT_HEADER_FOOTER_PATTERNS = [
    r"^\d{4}年年度报告$",
    r"^\d{4}年半年度报告$",
    r"^\d{4}年第一季度报告$",
    r"^\d{4}年第三季度报告$",
    r"^\d+\s*/\s*\d+$",
]

HIGH_VALUE_KEYWORDS = [
    "营业收入",
    "净利润",
    "扣除非经常性损益",
    "毛利率",
    "现金流",
    "亏损",
    "增长",
    "下降",
    "研发投入",
    "研发费用",
    "技术",
    "产品",
    "核心技术",
    "专利",
    "订单",
    "客户",
    "市场",
    "产能",
    "募集资金",
    "募投项目",
    "发行股票",
    "定向增发",
    "可转债",
    "融资",
    "限制性股票",
    "股票期权",
    "股权激励",
    "业绩考核",
    "解禁",
    "限售股",
    "风险提示",
    "退市",
    "特别处理",
    "减值",
    "诉讼",
    "仲裁",
]

REPORT_KEYWORD_BONUS = [
    "营业收入",
    "净利润",
    "毛利率",
    "研发投入",
    "核心技术",
    "市场",
    "订单",
    "产能",
    "风险因素",
]

EVENT_GOV_KEYWORD_BONUS = [
    "募集资金",
    "发行对象",
    "发行数量",
    "发行规模",
    "募投项目",
    "补充流动资金",
    "融资",
    "可转债",
    "增发",
    "向特定对象发行",
    "股权激励",
    "限制性股票",
    "股票期权",
    "业绩考核",
    "解禁",
    "限售股",
    "风险提示",
    "退市",
    "特别处理",
    "诉讼",
    "仲裁",
    "调整方案",
    "审议通过",
]


# ============================================================
# Basic text IO / normalization
# ============================================================

def load_txt(path: str | Path, encoding: str = "utf-8") -> str:
    path = Path(path)
    with path.open("r", encoding=encoding, errors="ignore") as f:
        return f.read()


def normalize_text(text: str) -> str:
    text = text.replace("\ufeff", "")
    text = text.replace("\u3000", " ")
    text = text.replace("\xa0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


# ============================================================
# Generic cleaning
# ============================================================

def strip_export_header(text: str) -> Tuple[str, List[str]]:
    removed = []
    kept_lines = []

    for line in text.split("\n"):
        line_strip = line.strip()
        matched = False
        for pat in EXPORT_HEADER_PATTERNS:
            if re.match(pat, line_strip):
                removed.append(pat)
                matched = True
                break
        if not matched:
            kept_lines.append(line)

    cleaned = "\n".join(kept_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(), removed


def strip_page_markers(text: str) -> Tuple[str, List[str]]:
    removed = []
    for pat in PAGE_MARKER_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            text = re.sub(pat, "\n", text, flags=re.IGNORECASE)
            removed.append(pat)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), removed


def strip_boilerplate(text: str) -> Tuple[str, List[str]]:
    removed = []
    for pat in BOILERPLATE_PATTERNS:
        if re.search(pat, text, flags=re.DOTALL):
            text = re.sub(pat, "\n", text, flags=re.DOTALL)
            removed.append(pat)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), removed


def drop_low_info_lines(text: str) -> Tuple[str, List[str]]:
    removed = []
    kept_lines = []

    for line in text.split("\n"):
        line_stripped = line.strip()
        if not line_stripped:
            kept_lines.append("")
            continue

        matched = False
        for pat in LOW_INFO_LINE_PATTERNS:
            if re.match(pat, line_stripped):
                removed.append(pat)
                matched = True
                break

        if not matched:
            kept_lines.append(line)

    cleaned = "\n".join(kept_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(), removed


def strip_report_headers_footers(text: str) -> Tuple[str, List[str]]:
    removed = []
    kept_lines = []

    for line in text.split("\n"):
        line_strip = line.strip()
        matched = False
        for pat in REPORT_HEADER_FOOTER_PATTERNS:
            if re.match(pat, line_strip):
                removed.append(pat)
                matched = True
                break

        if not matched:
            kept_lines.append(line)

    cleaned = "\n".join(kept_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip(), removed


def detect_legal_opinion(title: Optional[str], text: str) -> bool:
    title = title or ""
    text_head = text[:800]
    return ("法律意见书" in title) or ("法律意见书" in text_head) or ("法律意见" in text_head)


# ============================================================
# Report extraction
# ============================================================

def _find_heading_matches(text: str) -> List[Tuple[str, int]]:
    matches: List[Tuple[str, int]] = []
    for section_name, patterns in REPORT_SECTION_PATTERNS:
        for pat in patterns:
            for m in re.finditer(pat, text):
                matches.append((section_name, m.start()))
    matches.sort(key=lambda x: x[1])

    deduped: List[Tuple[str, int]] = []
    prev_pos = None
    for section_name, pos in matches:
        if prev_pos is None or abs(pos - prev_pos) > 20:
            deduped.append((section_name, pos))
            prev_pos = pos
    return deduped


def _extract_spans_by_headings(
    text: str,
    max_chars_per_section: int = 4000,
) -> Tuple[str, List[str]]:
    heading_matches = _find_heading_matches(text)
    if not heading_matches:
        return "", []

    chunks: List[str] = []
    selected_names: List[str] = []

    for i, (section_name, start) in enumerate(heading_matches):
        end = heading_matches[i + 1][1] if i + 1 < len(heading_matches) else len(text)
        chunk = text[start:end].strip()
        if not chunk:
            continue

        chunk = chunk[:max_chars_per_section]
        chunks.append(f"[SECTION: {section_name}]\n{chunk}")
        selected_names.append(section_name)

    merged = "\n\n".join(chunks).strip()
    return merged, selected_names


def _score_report_paragraph(paragraph: str) -> int:
    score = 0
    for kw in REPORT_KEYWORD_BONUS:
        if kw in paragraph:
            score += 2
    if re.search(r"(营业收入|净利润|毛利率|研发投入|订单|市场|产能|风险)", paragraph):
        score += 2
    if len(paragraph) >= 80:
        score += 1
    if len(paragraph) >= 300:
        score += 1
    return score


def _fallback_extract_report_text(
    text: str,
    max_paragraphs: int = 20,
    max_chars_total: int = 8000,
) -> Tuple[str, List[str]]:
    paragraphs = split_paragraphs(text)
    if not paragraphs:
        return text[:max_chars_total], ["fallback_truncate"]

    scored = [(p, _score_report_paragraph(p)) for p in paragraphs]
    scored.sort(key=lambda x: x[1], reverse=True)

    selected: List[str] = []
    total_chars = 0

    for para, score in scored:
        if score <= 0:
            continue
        if total_chars + len(para) > max_chars_total:
            break
        selected.append(para)
        total_chars += len(para)
        if len(selected) >= max_paragraphs:
            break

    if not selected:
        head_text = text[:max_chars_total]
        return head_text, ["fallback_head"]

    return "\n\n".join(selected).strip(), ["fallback_keyword_paragraphs"]


def extract_report_text(
    text: str,
    max_chars_per_section: int = 4000,
    max_chars_total: int = 12000,
) -> Tuple[str, List[str], str]:
    section_text, selected_sections = _extract_spans_by_headings(
        text=text,
        max_chars_per_section=max_chars_per_section,
    )

    if section_text:
        section_text = section_text[:max_chars_total]
        return section_text, selected_sections, "report_section_extraction"

    fallback_text, fallback_sections = _fallback_extract_report_text(
        text=text,
        max_chars_total=max_chars_total,
    )
    return fallback_text, fallback_sections, "report_fallback_extraction"


# ============================================================
# Event / governance extraction
# ============================================================

def _score_event_governance_paragraph(paragraph: str) -> int:
    score = 0

    for kw in EVENT_GOV_KEYWORD_BONUS:
        if kw in paragraph:
            score += 2

    for kw in HIGH_VALUE_KEYWORDS:
        if kw in paragraph:
            score += 1

    if re.search(
        r"(募集资金|发行对象|发行数量|发行规模|募投项目|补充流动资金|股权激励|限制性股票|股票期权|业绩考核|解禁|风险提示|退市|特别处理|诉讼|仲裁)",
        paragraph,
    ):
        score += 3

    if len(paragraph) >= 60:
        score += 1
    if len(paragraph) >= 250:
        score += 1

    return score


def simplify_event_or_governance_text(
    text: str,
    *,
    doc_group: str,
    title: Optional[str] = None,
    max_paragraphs: int = 20,
    max_chars_total: int = 7000,
) -> Tuple[str, List[str], str]:
    paragraphs = split_paragraphs(text)
    if not paragraphs:
        return text[:max_chars_total], ["fallback_truncate"], f"{doc_group}_fallback"

    is_legal_opinion = (doc_group == "governance") and detect_legal_opinion(title, text)

    scored = [(p, _score_event_governance_paragraph(p)) for p in paragraphs]
    scored.sort(key=lambda x: x[1], reverse=True)

    if is_legal_opinion:
        max_paragraphs = min(max_paragraphs, 10)
        max_chars_total = min(max_chars_total, 3500)

    selected: List[str] = []
    total_chars = 0

    for para, score in scored:
        if score <= 0:
            continue
        if total_chars + len(para) > max_chars_total:
            break
        selected.append(para)
        total_chars += len(para)
        if len(selected) >= max_paragraphs:
            break

    if not selected:
        selected = paragraphs[: min(10, len(paragraphs))]
        note = f"{doc_group}_head_fallback"
    else:
        note = f"{doc_group}_keyword_ranked_paragraphs"

    if is_legal_opinion:
        note = "governance_legal_opinion_simplified"

    text_out = "\n\n".join(selected).strip()
    return text_out, ["keyword_ranked_paragraphs"], note


# ============================================================
# Main API
# ============================================================

def preprocess_text(
    *,
    raw_text: str,
    doc_group: str,
    doc_type: Optional[str] = None,
    title: Optional[str] = None,
) -> PreprocessResult:
    text = normalize_text(raw_text)
    removed_patterns: List[str] = []

    text, removed = strip_export_header(text)
    removed_patterns.extend(removed)

    text, removed = strip_page_markers(text)
    removed_patterns.extend(removed)

    text, removed = strip_boilerplate(text)
    removed_patterns.extend(removed)

    text, removed = drop_low_info_lines(text)
    removed_patterns.extend(removed)

    if doc_group == "report":
        text, removed = strip_report_headers_footers(text)
        removed_patterns.extend(removed)
        processed_text, selected_sections, extraction_notes = extract_report_text(text)

    elif doc_group in {"event", "governance"}:
        processed_text, selected_sections, extraction_notes = simplify_event_or_governance_text(
            text,
            doc_group=doc_group,
            title=title,
        )

    else:
        processed_text = text[:7000]
        selected_sections = ["unknown_group_fallback"]
        extraction_notes = "unknown_group_fallback"

    processed_text = normalize_text(processed_text)

    return PreprocessResult(
        raw_text=raw_text,
        processed_text=processed_text,
        source_text_len=len(raw_text),
        processed_text_len=len(processed_text),
        selected_sections=selected_sections,
        removed_patterns=removed_patterns,
        extraction_notes=extraction_notes,
    )


def preprocess_file(
    *,
    txt_path: str | Path,
    doc_group: str,
    doc_type: Optional[str] = None,
    title: Optional[str] = None,
    encoding: str = "utf-8",
) -> PreprocessResult:
    raw_text = load_txt(txt_path, encoding=encoding)
    return preprocess_text(
        raw_text=raw_text,
        doc_group=doc_group,
        doc_type=doc_type,
        title=title,
    )