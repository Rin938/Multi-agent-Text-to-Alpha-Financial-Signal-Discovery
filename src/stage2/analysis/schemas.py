# src/stage2/analysis/schemas.py

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field, ConfigDict, field_validator


# ============================================================
# Column groups for DataFrame / parquet ordering
# ============================================================

IDENTITY_COLUMNS = [
    "announcement_id",
    "stock_id",
    "effective_date",
    "doc_type",
    "doc_group",
    "title",
]

SEMANTIC_COLUMNS = [
    "event_type",
    "primary_topic",
    "sentiment",
    "materiality_score",
]

PROPOSED_FACTOR_COLUMNS = [
    "earnings_signal",
    "growth_signal",
    "profitability_signal",
    "risk_signal",
    "financing_signal",
    "innovation_signal",
    "shareholder_alignment_signal",
    "governance_quality_signal",
]

EXPLANATION_COLUMNS = [
    "summary",
    "key_evidence",
    "reasoning",
    "confidence",
]

AUTO_FACTOR_COLUMNS = [
    "emerging_signal_1_name",
    "emerging_signal_1_value",
    "emerging_signal_2_name",
    "emerging_signal_2_value",
]

PROCESSING_COLUMNS = [
    "model_name",
    "prompt_version",
    "preprocess_version",
    "source_text_len",
    "processed_text_len",
    "selected_sections",
    "extraction_notes",
    "parse_status",
    "parse_error",
]

DOCUMENT_FEATURE_COLUMNS = (
    IDENTITY_COLUMNS
    + SEMANTIC_COLUMNS
    + PROPOSED_FACTOR_COLUMNS
    + EXPLANATION_COLUMNS
    + AUTO_FACTOR_COLUMNS
    + PROCESSING_COLUMNS
)


# ============================================================
# Controlled vocab
# ============================================================

DocGroup = Literal["report", "event", "governance"]

EventType = Literal[
    "earnings_report",
    "financing_event",
    "equity_incentive_event",
    "unlock_event",
    "risk_warning_event",
    "special_treatment_delisting_event",
    "governance_update",
    "shareholder_meeting_event",
    "board_resolution_event",
    "routine_disclosure",
    "other_material_event",
]

PrimaryTopic = Literal[
    "performance",
    "growth_strategy",
    "capital_operation",
    "risk_disclosure",
    "technology_innovation",
    "corporate_governance",
    "regulatory",
    "mixed",
    "other",
]

SignalValue = Literal[-1, 0, 1]
SentimentValue = Literal[-1, 0, 1]


# ============================================================
# LLM raw output schema
# ============================================================

class SemanticOutput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        protected_namespaces=(),
    )

    event_type: EventType
    primary_topic: PrimaryTopic
    sentiment: SentimentValue
    materiality_score: float = Field(ge=0.0, le=1.0)


class ProposedFactorOutput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        protected_namespaces=(),
    )

    earnings_signal: SignalValue
    growth_signal: SignalValue
    profitability_signal: SignalValue
    risk_signal: SignalValue
    financing_signal: SignalValue
    innovation_signal: SignalValue
    shareholder_alignment_signal: SignalValue
    governance_quality_signal: SignalValue


class ExplanationOutput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        protected_namespaces=(),
    )

    summary: str = Field(min_length=1)
    key_evidence: List[str] = Field(default_factory=list)
    reasoning: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("key_evidence")
    @classmethod
    def _normalize_key_evidence(cls, v: List[str]) -> List[str]:
        cleaned: List[str] = []
        for x in v:
            x = str(x).strip()
            if x:
                cleaned.append(x[:300])
        return cleaned[:5]


class EmergingSignalOutput(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        protected_namespaces=(),
    )

    name: Optional[str] = None
    value: Optional[SignalValue] = None

    @field_validator("name")
    @classmethod
    def _normalize_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v = str(v).strip()
        return v if v else None

    @field_validator("value")
    @classmethod
    def _check_pairing(cls, v, info):
        name = info.data.get("name")
        if name is None and v is not None:
            raise ValueError("Emerging signal value must be null if name is null.")
        return v


class DocumentAnalysisOutput(BaseModel):
    """
    STRICT JSON schema returned by LLM.
    Identity fields are NOT returned by the LLM and must be injected programmatically.
    """
    model_config = ConfigDict(
        extra="forbid",
        protected_namespaces=(),
    )

    semantic: SemanticOutput
    proposed_factors: ProposedFactorOutput
    explanation: ExplanationOutput
    emerging_signal_1: Optional[EmergingSignalOutput] = None
    emerging_signal_2: Optional[EmergingSignalOutput] = None


# ============================================================
# Final row schema for document_features.parquet
# ============================================================

class DocumentFeatureRow(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        protected_namespaces=(),
    )

    # ---------- identity layer ----------
    announcement_id: str
    stock_id: str
    effective_date: str
    doc_type: str
    doc_group: DocGroup
    title: str

    # ---------- semantic layer ----------
    event_type: str
    primary_topic: str
    sentiment: int
    materiality_score: float

    # ---------- proposed factor layer ----------
    earnings_signal: int
    growth_signal: int
    profitability_signal: int
    risk_signal: int
    financing_signal: int
    innovation_signal: int
    shareholder_alignment_signal: int
    governance_quality_signal: int

    # ---------- explanation layer ----------
    summary: str
    key_evidence: List[str]
    reasoning: str
    confidence: float

    # ---------- emerging factor layer ----------
    emerging_signal_1_name: Optional[str] = None
    emerging_signal_1_value: Optional[int] = None
    emerging_signal_2_name: Optional[str] = None
    emerging_signal_2_value: Optional[int] = None

    # ---------- processing / audit layer ----------
    model_name: Optional[str] = None
    prompt_version: Optional[str] = None
    preprocess_version: Optional[str] = None
    source_text_len: Optional[int] = None
    processed_text_len: Optional[int] = None
    selected_sections: Optional[List[str]] = None
    extraction_notes: Optional[str] = None
    parse_status: Optional[str] = None
    parse_error: Optional[str] = None


# ============================================================
# Flatten helper
# ============================================================

def flatten_analysis_output(
    *,
    announcement_id: str,
    stock_id: str,
    effective_date: str,
    doc_type: str,
    doc_group: str,
    title: str,
    analysis: DocumentAnalysisOutput,
    model_name: Optional[str] = None,
    prompt_version: Optional[str] = None,
    preprocess_version: Optional[str] = None,
    source_text_len: Optional[int] = None,
    processed_text_len: Optional[int] = None,
    selected_sections: Optional[List[str]] = None,
    extraction_notes: Optional[str] = None,
    parse_status: str = "success",
    parse_error: Optional[str] = None,
) -> dict:
    """
    Convert validated LLM output + program-side identity fields into one flat row.
    """
    es1 = analysis.emerging_signal_1
    es2 = analysis.emerging_signal_2

    row = {
        # identity
        "announcement_id": announcement_id,
        "stock_id": stock_id,
        "effective_date": effective_date,
        "doc_type": doc_type,
        "doc_group": doc_group,
        "title": title,

        # semantic
        "event_type": analysis.semantic.event_type,
        "primary_topic": analysis.semantic.primary_topic,
        "sentiment": analysis.semantic.sentiment,
        "materiality_score": analysis.semantic.materiality_score,

        # factors
        "earnings_signal": analysis.proposed_factors.earnings_signal,
        "growth_signal": analysis.proposed_factors.growth_signal,
        "profitability_signal": analysis.proposed_factors.profitability_signal,
        "risk_signal": analysis.proposed_factors.risk_signal,
        "financing_signal": analysis.proposed_factors.financing_signal,
        "innovation_signal": analysis.proposed_factors.innovation_signal,
        "shareholder_alignment_signal": analysis.proposed_factors.shareholder_alignment_signal,
        "governance_quality_signal": analysis.proposed_factors.governance_quality_signal,

        # explanation
        "summary": analysis.explanation.summary,
        "key_evidence": analysis.explanation.key_evidence,
        "reasoning": analysis.explanation.reasoning,
        "confidence": analysis.explanation.confidence,

        # emerging
        "emerging_signal_1_name": es1.name if es1 is not None else None,
        "emerging_signal_1_value": es1.value if es1 is not None else None,
        "emerging_signal_2_name": es2.name if es2 is not None else None,
        "emerging_signal_2_value": es2.value if es2 is not None else None,

        # processing / audit
        "model_name": model_name,
        "prompt_version": prompt_version,
        "preprocess_version": preprocess_version,
        "source_text_len": source_text_len,
        "processed_text_len": processed_text_len,
        "selected_sections": selected_sections,
        "extraction_notes": extraction_notes,
        "parse_status": parse_status,
        "parse_error": parse_error,
    }

    # final validation before writing parquet
    validated = DocumentFeatureRow(**row)
    return validated.model_dump()