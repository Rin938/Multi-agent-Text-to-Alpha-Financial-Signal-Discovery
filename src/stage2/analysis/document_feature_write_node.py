# src/stage2/analysis/document_feature_write_node.py

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from .context_node import DocumentContext
from .schemas import (
    DOCUMENT_FEATURE_COLUMNS,
    DocumentAnalysisOutput,
    DocumentFeatureRow,
    flatten_analysis_output,
)
from .text_analysis_agent import AgentRunResult


class DocumentFeatureWriteNode:
    """
    Materialize validated document-level analysis into flat rows and optionally
    write them to document_features.parquet.

    Responsibilities:
    1. convert analysis output into one flat row
    2. validate final row with DocumentFeatureRow
    3. align output columns
    4. optionally append / overwrite parquet
    """

    def __init__(
        self,
        output_path: str | Path,
    ):
        self.output_path = Path(output_path)

    # =========================================================
    # Row building
    # =========================================================

    def build_row(
        self,
        *,
        context: DocumentContext,
        analysis: DocumentAnalysisOutput,
        model_name: str,
        prompt_version: Optional[str] = None,
        parse_status: str = "success",
        parse_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        row = flatten_analysis_output(
            announcement_id=context.announcement_id,
            stock_id=context.stock_id,
            effective_date=context.effective_date,
            doc_type=context.doc_type,
            doc_group=context.doc_group,
            title=context.title,
            analysis=analysis,
            model_name=model_name,
            prompt_version=prompt_version,
            preprocess_version=context.preprocess_version,
            source_text_len=context.source_text_len,
            processed_text_len=context.processed_text_len,
            selected_sections=context.selected_sections,
            extraction_notes=context.extraction_notes,
            parse_status=parse_status,
            parse_error=parse_error,
        )

        validated = DocumentFeatureRow(**row)
        row = validated.model_dump()

        # enforce stable column order
        ordered_row = {col: row.get(col, None) for col in DOCUMENT_FEATURE_COLUMNS}
        return ordered_row

    def build_row_from_agent_result(
        self,
        run_result: AgentRunResult,
        *,
        model_name: str,
        prompt_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.build_row(
            context=run_result.context,
            analysis=run_result.call_result.analysis,
            model_name=model_name,
            prompt_version=prompt_version,
            parse_status="success",
            parse_error=None,
        )

    def build_failed_row(
        self,
        *,
        context: DocumentContext,
        model_name: str,
        prompt_version: Optional[str] = None,
        parse_error: str = "",
    ) -> Dict[str, Any]:
        row = {
            # identity
            "announcement_id": context.announcement_id,
            "stock_id": context.stock_id,
            "effective_date": context.effective_date,
            "doc_type": context.doc_type,
            "doc_group": context.doc_group,
            "title": context.title,

            # semantic
            "event_type": "routine_disclosure",
            "primary_topic": "other",
            "sentiment": 0,
            "materiality_score": 0.0,

            # factors
            "earnings_signal": 0,
            "growth_signal": 0,
            "profitability_signal": 0,
            "risk_signal": 0,
            "financing_signal": 0,
            "innovation_signal": 0,
            "shareholder_alignment_signal": 0,
            "governance_quality_signal": 0,

            # explanation
            "summary": "",
            "key_evidence": [],
            "reasoning": "",
            "confidence": 0.0,

            # emerging
            "emerging_signal_1_name": None,
            "emerging_signal_1_value": None,
            "emerging_signal_2_name": None,
            "emerging_signal_2_value": None,

            # processing
            "model_name": model_name,
            "prompt_version": prompt_version,
            "preprocess_version": context.preprocess_version,
            "source_text_len": context.source_text_len,
            "processed_text_len": context.processed_text_len,
            "selected_sections": context.selected_sections,
            "extraction_notes": context.extraction_notes,
            "parse_status": "failed",
            "parse_error": str(parse_error),
        }

        validated = DocumentFeatureRow(**row)
        row = validated.model_dump()

        ordered_row = {col: row.get(col, None) for col in DOCUMENT_FEATURE_COLUMNS}
        return ordered_row

    # =========================================================
    # DataFrame helpers
    # =========================================================

    @staticmethod
    def rows_to_df(rows: Iterable[Dict[str, Any]]) -> pd.DataFrame:
        rows = list(rows)
        if not rows:
            return pd.DataFrame(columns=DOCUMENT_FEATURE_COLUMNS)

        df = pd.DataFrame(rows)

        for col in DOCUMENT_FEATURE_COLUMNS:
            if col not in df.columns:
                df[col] = None

        df = df[DOCUMENT_FEATURE_COLUMNS]
        return df

    # =========================================================
    # Parquet writing
    # =========================================================

    def write_rows(
        self,
        rows: Iterable[Dict[str, Any]],
        *,
        mode: str = "append",
        deduplicate_on: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        mode:
            - "append": append to existing parquet if present
            - "overwrite": overwrite existing parquet

        deduplicate_on:
            column list used to drop duplicates after concat
            default recommended: ["announcement_id"]
        """
        new_df = self.rows_to_df(rows)

        if mode not in {"append", "overwrite"}:
            raise ValueError("mode must be one of {'append', 'overwrite'}")

        if mode == "overwrite" or not self.output_path.exists():
            out_df = new_df.copy()
        else:
            old_df = pd.read_parquet(self.output_path)
            for col in DOCUMENT_FEATURE_COLUMNS:
                if col not in old_df.columns:
                    old_df[col] = None
            old_df = old_df[DOCUMENT_FEATURE_COLUMNS]
            out_df = pd.concat([old_df, new_df], axis=0, ignore_index=True)

        if deduplicate_on is None:
            deduplicate_on = ["announcement_id"]

        out_df = out_df.drop_duplicates(subset=deduplicate_on, keep="last").reset_index(drop=True)

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(self.output_path, index=False)

        return out_df

    def write_one(
        self,
        row: Dict[str, Any],
        *,
        mode: str = "append",
        deduplicate_on: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        return self.write_rows(
            [row],
            mode=mode,
            deduplicate_on=deduplicate_on,
        )