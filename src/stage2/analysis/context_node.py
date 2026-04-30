# src/stage2/analysis/context_node.py

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from .text_preprocess import (
    PREPROCESS_VERSION,
    PreprocessResult,
    preprocess_file,
)
from .prompts import (
    REPORT_SYSTEM_PROMPT,
    build_report_user_prompt,
    EVENT_SYSTEM_PROMPT,
    build_event_user_prompt,
    GOVERNANCE_SYSTEM_PROMPT,
    build_governance_user_prompt,
)


# ============================================================
# Context container
# ============================================================

@dataclass
class DocumentContext:
    """
    Standard single-document context passed from preprocessing/node layer
    to TextAnalysisAgent.
    """

    # ---------- identity ----------
    announcement_id: str
    stock_id: str
    effective_date: str
    doc_type: str
    doc_group: str
    title: str
    txt_path: str

    # ---------- preprocess output ----------
    raw_text: str
    processed_text: str
    source_text_len: int
    processed_text_len: int
    selected_sections: list[str]
    removed_patterns: list[str]
    extraction_notes: Optional[str]

    # ---------- prompt routing ----------
    system_prompt: str
    user_prompt: str
    prompt_name: str

    # ---------- metadata ----------
    preprocess_version: str = PREPROCESS_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ============================================================
# Prompt routing
# ============================================================

def build_prompts_for_document(
    *,
    doc_group: str,
    title: str,
    doc_type: str,
    processed_text: str,
) -> tuple[str, str, str]:
    """
    Returns:
        system_prompt, user_prompt, prompt_name
    """
    if doc_group == "report":
        return (
            REPORT_SYSTEM_PROMPT,
            build_report_user_prompt(
                title=title,
                doc_type=doc_type,
                text=processed_text,
            ),
            "report",
        )

    if doc_group == "event":
        return (
            EVENT_SYSTEM_PROMPT,
            build_event_user_prompt(
                title=title,
                doc_type=doc_type,
                text=processed_text,
            ),
            "event",
        )

    if doc_group == "governance":
        return (
            GOVERNANCE_SYSTEM_PROMPT,
            build_governance_user_prompt(
                title=title,
                doc_type=doc_type,
                text=processed_text,
            ),
            "governance",
        )

    raise ValueError(f"Unsupported doc_group: {doc_group}")


# ============================================================
# Row validation / normalization
# ============================================================

REQUIRED_DOCUMENT_MASTER_COLUMNS = [
    "announcement_id",
    "stock_id",
    "effective_date",
    "doc_type",
    "doc_group",
    "title",
    "txt_path",
]


def validate_document_row(row: pd.Series | Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(row, pd.Series):
        row_dict = row.to_dict()
    else:
        row_dict = dict(row)

    missing = [c for c in REQUIRED_DOCUMENT_MASTER_COLUMNS if c not in row_dict]
    if missing:
        raise KeyError(f"Missing required document_master columns: {missing}")

    out = {}
    for c in REQUIRED_DOCUMENT_MASTER_COLUMNS:
        v = row_dict.get(c)

        if pd.isna(v):
            raise ValueError(f"Required field is null: {c}")

        out[c] = str(v).strip()

    if out["doc_group"] not in {"report", "event", "governance"}:
        raise ValueError(f"Invalid doc_group: {out['doc_group']}")

    if not out["txt_path"]:
        raise ValueError("txt_path is empty")

    return out


# ============================================================
# Main node
# ============================================================

class DocumentContextNode:
    """
    Build a single-document analysis context from one document_master row.

    Responsibilities:
    1. validate row
    2. load txt and preprocess text
    3. route prompt by doc_group
    4. package a stable DocumentContext for TextAnalysisAgent
    """

    def __init__(self, base_dir: str | Path | None = None):
        self.base_dir = Path(base_dir) if base_dir is not None else None

    def _resolve_txt_path(self, txt_path: str) -> Path:
        p = Path(txt_path)
        if p.is_absolute():
            return p

        if self.base_dir is not None:
            return (self.base_dir / p).resolve()

        return p.resolve()

    def build_context(
        self,
        row: pd.Series | Dict[str, Any],
    ) -> DocumentContext:
        row_dict = validate_document_row(row)

        txt_path = self._resolve_txt_path(row_dict["txt_path"])
        if not txt_path.exists():
            raise FileNotFoundError(f"txt_path does not exist: {txt_path}")

        preprocess_result: PreprocessResult = preprocess_file(
            txt_path=txt_path,
            doc_group=row_dict["doc_group"],
            doc_type=row_dict["doc_type"],
            title=row_dict["title"],
        )

        system_prompt, user_prompt, prompt_name = build_prompts_for_document(
            doc_group=row_dict["doc_group"],
            title=row_dict["title"],
            doc_type=row_dict["doc_type"],
            processed_text=preprocess_result.processed_text,
        )

        return DocumentContext(
            # identity
            announcement_id=row_dict["announcement_id"],
            stock_id=row_dict["stock_id"],
            effective_date=row_dict["effective_date"],
            doc_type=row_dict["doc_type"],
            doc_group=row_dict["doc_group"],
            title=row_dict["title"],
            txt_path=str(txt_path),

            # preprocess
            raw_text=preprocess_result.raw_text,
            processed_text=preprocess_result.processed_text,
            source_text_len=preprocess_result.source_text_len,
            processed_text_len=preprocess_result.processed_text_len,
            selected_sections=preprocess_result.selected_sections,
            removed_patterns=preprocess_result.removed_patterns,
            extraction_notes=preprocess_result.extraction_notes,

            # prompt
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            prompt_name=prompt_name,
        )

    __call__ = build_context


# ============================================================
# Convenience helpers
# ============================================================

def build_document_context_from_row(
    row: pd.Series | Dict[str, Any],
    *,
    base_dir: str | Path | None = None,
) -> DocumentContext:
    node = DocumentContextNode(base_dir=base_dir)
    return node.build_context(row)


def build_document_context_df(
    df: pd.DataFrame,
    *,
    n: Optional[int] = None,
    base_dir: str | Path | None = None,
) -> list[DocumentContext]:
    node = DocumentContextNode(base_dir=base_dir)

    if n is not None:
        df = df.head(n)

    contexts: list[DocumentContext] = []
    for _, row in df.iterrows():
        contexts.append(node.build_context(row))
    return contexts