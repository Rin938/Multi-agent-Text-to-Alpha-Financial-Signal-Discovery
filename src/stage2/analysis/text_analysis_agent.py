# src/stage2/analysis/text_analysis_agent.py

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol

from openai import OpenAI

from .context_node import DocumentContext
from .schemas import (
    DocumentAnalysisOutput,
    flatten_analysis_output,
)


DEFAULT_MODEL_NAME = "gpt-4.1-mini"
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_SLEEP_SECONDS = 1.0


@dataclass
class AnalysisCallResult:
    raw_text: str
    parsed_json: Dict[str, Any]
    analysis: DocumentAnalysisOutput


@dataclass
class AgentRunResult:
    context: DocumentContext
    call_result: AnalysisCallResult


class LLMClientProtocol(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        ...


class OpenAIChatClient:
    def __init__(
        self,
        model: str = DEFAULT_MODEL_NAME,
        temperature: float = 0.0,
    ):
        self.client = OpenAI()
        self.model = model
        self.temperature = temperature

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = resp.choices[0].message.content
        return "" if content is None else str(content)


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return text


def extract_json_block(text: str) -> str:
    text = _strip_code_fence(text)

    fenced_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced_match:
        return fenced_match.group(1).strip()

    first = text.find("{")
    last = text.rfind("}")
    if first != -1 and last != -1 and first < last:
        return text[first:last + 1].strip()

    raise ValueError("Could not locate JSON object in model output.")


def _normalize_signal_value(v: Any) -> int:
    try:
        v = int(v)
    except (TypeError, ValueError):
        return 0
    if v not in (-1, 0, 1):
        return 0
    return v


def _normalize_score_01(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def _normalize_nonempty_text(v: Any, fallback: str) -> str:
    s = "" if v is None else str(v).strip()
    return s if s else fallback


def _normalize_event_type(v: Any) -> str:
    s = "" if v is None else str(v).strip()

    allowed = {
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
    }
    if s in allowed:
        return s

    mapping = {
        "annual_report": "earnings_report",
        "semiannual_report": "earnings_report",
        "quarterly_report": "earnings_report",
        "q1_report": "earnings_report",
        "q3_report": "earnings_report",
        "financial_report": "earnings_report",
        "performance_update": "earnings_report",
        "report": "earnings_report",
        "board_resolution": "board_resolution_event",
        "shareholder_meeting": "shareholder_meeting_event",
        "equity_incentive": "equity_incentive_event",
        "risk_warning": "risk_warning_event",
        "delisting": "special_treatment_delisting_event",
        "st_delisting": "special_treatment_delisting_event",
    }
    return mapping.get(s, "routine_disclosure")


def _normalize_primary_topic(v: Any) -> str:
    s = "" if v is None else str(v).strip()

    allowed = {
        "performance",
        "growth_strategy",
        "capital_operation",
        "risk_disclosure",
        "technology_innovation",
        "corporate_governance",
        "regulatory",
        "mixed",
        "other",
    }
    if s in allowed:
        return s

    mapping = {
        "earnings": "performance",
        "financial_performance": "performance",
        "profitability": "performance",
        "operations": "performance",
        "growth": "growth_strategy",
        "expansion": "growth_strategy",
        "capital_markets": "capital_operation",
        "financing": "capital_operation",
        "risk": "risk_disclosure",
        "innovation": "technology_innovation",
        "technology": "technology_innovation",
        "governance": "corporate_governance",
        "compliance": "regulatory",
    }
    return mapping.get(s, "other")


def _normalize_emerging_signal(v: Any) -> Optional[Dict[str, Any]]:
    """
    Conservative strategy:
    - only keep emerging signal if it matches the intended schema closely
    - otherwise discard as None
    """
    if v is None:
        return None

    if not isinstance(v, dict):
        return None

    # preferred exact schema
    name = v.get("name", None)
    value = v.get("value", None)

    if name is not None:
        name = str(name).strip()
        if not name:
            return None
        return {
            "name": name[:100],
            "value": _normalize_signal_value(value),
        }

    # fallback: if model used "theme", map it to name, but still be conservative
    theme = v.get("theme", None)
    if theme is not None:
        theme = str(theme).strip()
        if theme:
            return {
                "name": theme[:100],
                "value": 0,
            }

    return None


def _normalize_analysis_output(parsed: Dict[str, Any]) -> Dict[str, Any]:
    semantic_in = parsed.get("semantic", {}) or {}
    factors_in = parsed.get("proposed_factors", {}) or {}
    explanation_in = parsed.get("explanation", {}) or {}

    key_evidence = explanation_in.get("key_evidence", [])
    if not isinstance(key_evidence, list):
        key_evidence = [str(key_evidence)] if key_evidence is not None else []
    key_evidence = [str(x).strip()[:300] for x in key_evidence if str(x).strip()][:5]

    normalized = {
        "semantic": {
            "event_type": _normalize_event_type(semantic_in.get("event_type")),
            "primary_topic": _normalize_primary_topic(semantic_in.get("primary_topic")),
            "sentiment": _normalize_signal_value(semantic_in.get("sentiment", 0)),
            "materiality_score": _normalize_score_01(
                semantic_in.get("materiality_score", 0.0),
                default=0.0,
            ),
        },
        "proposed_factors": {
            "earnings_signal": _normalize_signal_value(factors_in.get("earnings_signal", 0)),
            "growth_signal": _normalize_signal_value(factors_in.get("growth_signal", 0)),
            "profitability_signal": _normalize_signal_value(factors_in.get("profitability_signal", 0)),
            "risk_signal": _normalize_signal_value(factors_in.get("risk_signal", 0)),
            "financing_signal": _normalize_signal_value(factors_in.get("financing_signal", 0)),
            "innovation_signal": _normalize_signal_value(factors_in.get("innovation_signal", 0)),
            "shareholder_alignment_signal": _normalize_signal_value(
                factors_in.get("shareholder_alignment_signal", 0)
            ),
            "governance_quality_signal": _normalize_signal_value(
                factors_in.get("governance_quality_signal", 0)
            ),
        },
        "explanation": {
            "summary": _normalize_nonempty_text(
                explanation_in.get("summary"),
                fallback="No concise summary produced.",
            ),
            "key_evidence": key_evidence,
            "reasoning": _normalize_nonempty_text(
                explanation_in.get("reasoning"),
                fallback="Model output did not provide explicit reasoning.",
            ),
            "confidence": _normalize_score_01(
                explanation_in.get("confidence", 0.0),
                default=0.0,
            ),
        },
        "emerging_signal_1": _normalize_emerging_signal(parsed.get("emerging_signal_1")),
        "emerging_signal_2": _normalize_emerging_signal(parsed.get("emerging_signal_2")),
    }
    return normalized


def parse_analysis_output(raw_text: str) -> AnalysisCallResult:
    json_text = extract_json_block(raw_text)

    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON decode failed: {e}") from e

    normalized = _normalize_analysis_output(parsed)

    try:
        analysis = DocumentAnalysisOutput(**normalized)
    except Exception as e:
        raise ValueError(f"Schema validation failed: {e}") from e

    return AnalysisCallResult(
        raw_text=raw_text,
        parsed_json=normalized,
        analysis=analysis,
    )


class TextAnalysisAgent:
    def __init__(
        self,
        llm_client: Optional[LLMClientProtocol] = None,
        *,
        model_name: str = DEFAULT_MODEL_NAME,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_sleep_seconds: float = DEFAULT_RETRY_SLEEP_SECONDS,
    ):
        self.model_name = model_name
        self.max_retries = max_retries
        self.retry_sleep_seconds = retry_sleep_seconds
        self.llm_client = llm_client or OpenAIChatClient(model=model_name, temperature=0.0)

    def _call_model(self, context: DocumentContext) -> str:
        return self.llm_client.generate(
            system_prompt=context.system_prompt,
            user_prompt=context.user_prompt,
        )

    def analyze(self, context: DocumentContext) -> AgentRunResult:
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                raw_text = self._call_model(context)
                call_result = parse_analysis_output(raw_text)
                return AgentRunResult(
                    context=context,
                    call_result=call_result,
                )
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(self.retry_sleep_seconds)
                else:
                    break

        raise RuntimeError(
            f"TextAnalysisAgent failed after {self.max_retries + 1} attempts. "
            f"announcement_id={context.announcement_id}, "
            f"doc_group={context.doc_group}, "
            f"error={last_err}"
        ) from last_err

    __call__ = analyze

    def to_document_feature_row(
        self,
        run_result: AgentRunResult,
        *,
        prompt_version: Optional[str] = None,
    ) -> dict:
        context = run_result.context
        analysis = run_result.call_result.analysis

        return flatten_analysis_output(
            announcement_id=context.announcement_id,
            stock_id=context.stock_id,
            effective_date=context.effective_date,
            doc_type=context.doc_type,
            doc_group=context.doc_group,
            title=context.title,
            analysis=analysis,
            model_name=self.model_name,
            prompt_version=prompt_version,
            preprocess_version=context.preprocess_version,
            source_text_len=context.source_text_len,
            processed_text_len=context.processed_text_len,
            selected_sections=context.selected_sections,
            extraction_notes=context.extraction_notes,
            parse_status="success",
            parse_error=None,
        )

    def analyze_to_row(
        self,
        context: DocumentContext,
        *,
        prompt_version: Optional[str] = None,
    ) -> dict:
        run_result = self.analyze(context)
        return self.to_document_feature_row(
            run_result,
            prompt_version=prompt_version,
        )

    def analyze_to_row_safe(
        self,
        context: DocumentContext,
        *,
        prompt_version: Optional[str] = None,
    ) -> dict:
        try:
            return self.analyze_to_row(
                context,
                prompt_version=prompt_version,
            )
        except Exception as e:
            return {
                "announcement_id": context.announcement_id,
                "stock_id": context.stock_id,
                "effective_date": context.effective_date,
                "doc_type": context.doc_type,
                "doc_group": context.doc_group,
                "title": context.title,
                "event_type": "routine_disclosure",
                "primary_topic": "other",
                "sentiment": 0,
                "materiality_score": 0.0,
                "earnings_signal": 0,
                "growth_signal": 0,
                "profitability_signal": 0,
                "risk_signal": 0,
                "financing_signal": 0,
                "innovation_signal": 0,
                "shareholder_alignment_signal": 0,
                "governance_quality_signal": 0,
                "summary": "",
                "key_evidence": [],
                "reasoning": "",
                "confidence": 0.0,
                "emerging_signal_1_name": None,
                "emerging_signal_1_value": None,
                "emerging_signal_2_name": None,
                "emerging_signal_2_value": None,
                "model_name": self.model_name,
                "prompt_version": prompt_version,
                "preprocess_version": context.preprocess_version,
                "source_text_len": context.source_text_len,
                "processed_text_len": context.processed_text_len,
                "selected_sections": context.selected_sections,
                "extraction_notes": context.extraction_notes,
                "parse_status": "failed",
                "parse_error": str(e),
            }