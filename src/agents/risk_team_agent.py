# src/agents/risk_team_agent.py

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from datetime import datetime
import pandas as pd

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


def _get_llm() -> ChatOpenAI:
    """
    Return a chat model instance for risk-related reasoning.
    Temperature is set low to keep outputs stable and structured.
    """
    return ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.2,
    )


def _build_context_snapshot(
    analyst_report: Dict[str, Any],
    strategy_spec: Dict[str, Any],
    trade_spec: Dict[str, Any],
    risk_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Build a compact JSON-able context object for the risk team.
    We intentionally keep only the most relevant fields to avoid prompt bloat.
    """

    # Make a shallow copy and convert Timestamp-like objects to strings
    clean_risk_summary: Dict[str, Any] = dict(risk_summary)
    date_val = clean_risk_summary.get("date")
    if isinstance(date_val, (pd.Timestamp, datetime)):
        # Use ISO string for JSON
        clean_risk_summary["date"] = date_val.isoformat()
    elif date_val is not None:
        # Fallback: just cast to string
        clean_risk_summary["date"] = str(date_val)

    return {
        "market_regime": analyst_report.get("market_regime"),
        "risk_flags": analyst_report.get("risk_flags"),
        "style_preference": analyst_report.get("style_preference"),
        "notes": analyst_report.get("notes"),

        "strategy_spec": {
            "selected_factors": strategy_spec.get("selected_factors"),
            "factor_weights": strategy_spec.get("factor_weights"),
            "scoring_direction": strategy_spec.get("scoring_direction"),
        },

        "trade_spec": {
            "top_k": trade_spec.get("top_k"),
            "weighting_scheme": trade_spec.get("weighting_scheme"),
            "max_single_weight": trade_spec.get("max_single_weight"),
            "min_single_weight": trade_spec.get("min_single_weight"),
            "cash_weight": trade_spec.get("cash_weight"),
            "notes": trade_spec.get("notes"),
        },

        "risk_summary": clean_risk_summary,
    }


def _call_risk_side(
    llm: ChatOpenAI,
    role_name: str,
    risk_style: str,
    context_snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Call one side of the risk debate (optimistic or pessimistic).

    The model is asked to return STRICT JSON; we still wrap parsing
    in a try/except to be robust to minor formatting issues.
    """
    system_prompt = f"""
You are {role_name}, a risk officer in an A-share equity long-only fund.

Your style: {risk_style}.

You receive:
- A market and factor analysis from the research team.
- A proposed factor-based strategy and trade specification.
- Simple portfolio concentration metrics.

Your job:
1) Assess whether the proposed portfolio risk is acceptable.
2) Suggest numeric adjustments for:
   - cash_weight (0.0–0.3),
   - max_single_weight (0.0–0.2),
   - top_k (1–30),
   to either increase or decrease risk according to your style.
3) Provide a short natural-language explanation.

Return ONLY a single JSON object with the following structure:

{{
  "risk_stance": "more_risk" | "less_risk" | "ok",
  "comment": "short explanation in English",
  "proposed_changes": {{
    "cash_weight": float | null,
    "max_single_weight": float | null,
    "top_k": int | null
  }}
}}
""".strip()

    human_prompt = (
        "Here is the current context as JSON:\n\n"
        f"```json\n{json.dumps(context_snapshot, ensure_ascii=False)}\n```"
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]
    resp = llm.invoke(messages)
    text = resp.content

    # Try to parse JSON; if it fails, fall back to a wrapper.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
        else:
            return {"raw_text": text}
    except Exception:
        return {"raw_text": text}


def _safe_float(x: Optional[Any], default: Optional[float] = None) -> Optional[float]:
    """Safely cast to float or return default if None / invalid."""
    if x is None:
        return default
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _safe_int(x: Optional[Any], default: Optional[int] = None) -> Optional[int]:
    """Safely cast to int or return default if None / invalid."""
    if x is None:
        return default
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


def run_risk_team(
    analyst_report: Dict[str, Any],
    strategy_spec: Dict[str, Any],
    trade_spec: Dict[str, Any],
    risk_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Run the full risk team process:
      - Optimistic risk officer (risk-on bias)
      - Pessimistic risk officer (risk-off bias)
      - Risk manager that reconciles both opinions

    For now, the output is advisory and does NOT automatically change the
    trade_spec used by the execution node. We produce an "effective_trade_spec"
    suggestion that can be optionally wired into the graph later.
    """
    llm = _get_llm()
    context_snapshot = _build_context_snapshot(
        analyst_report=analyst_report,
        strategy_spec=strategy_spec,
        trade_spec=trade_spec,
        risk_summary=risk_summary,
    )

    # 1) Optimistic side
    optimist = _call_risk_side(
        llm=llm,
        role_name="OptimisticRiskOfficer",
        risk_style="you are slightly aggressive and willing to increase risk when the opportunity is good, but still avoid catastrophic drawdowns.",
        context_snapshot=context_snapshot,
    )

    # 2) Pessimistic side
    pessimist = _call_risk_side(
        llm=llm,
        role_name="PessimisticRiskOfficer",
        risk_style="you are conservative and focus on capital preservation, preferring to cut risk when there is uncertainty.",
        context_snapshot=context_snapshot,
    )

    # 3) Risk manager: reconcile both and propose final numeric adjustments
    manager_system = """
You are the Head of Risk for an A-share long-only equity fund.

You receive:
- The original trade specification from the portfolio manager.
- An optimistic risk officer opinion.
- A pessimistic risk officer opinion.

Your job:
1) Read both views and the context.
2) Decide whether to:
   - keep the original risk settings, or
   - moderately adjust cash_weight, max_single_weight, and/or top_k.
3) Stay within these bounds:
   - 0.0 <= cash_weight <= 0.30
   - 0.0 <= max_single_weight <= 0.20
   - 1 <= top_k <= 30
4) Keep changes RELATIVELY SMALL vs original trade_spec (no extreme swings).

Return ONLY a single JSON object:

{
  "summary": "short explanation in English",
  "proposed_trade_spec": {
    "cash_weight": float | null,
    "max_single_weight": float | null,
    "top_k": int | null
  }
}
""".strip()

    manager_human = (
        "Context snapshot:\n"
        f"```json\n{json.dumps(context_snapshot, ensure_ascii=False)}\n```\n\n"
        "Optimistic officer output:\n"
        f"```json\n{json.dumps(optimist, ensure_ascii=False)}\n```\n\n"
        "Pessimistic officer output:\n"
        f"```json\n{json.dumps(pessimist, ensure_ascii=False)}\n```"
    )

    manager_resp = llm.invoke(
        [
            SystemMessage(content=manager_system),
            HumanMessage(content=manager_human),
        ]
    )
    manager_text = manager_resp.content
    try:
        manager_parsed = json.loads(manager_text)
    except Exception:
        manager_parsed = {"raw_text": manager_text}

    # Build an "effective_trade_spec" suggestion by combining original spec
    # with manager's numeric proposals, while clipping to safe ranges.
    proposed_spec = manager_parsed.get("proposed_trade_spec") or {}

    orig_cash = _safe_float(trade_spec.get("cash_weight"), 0.0)
    orig_max_single = _safe_float(trade_spec.get("max_single_weight"), 0.1)
    orig_top_k = _safe_int(trade_spec.get("top_k"), 15)

    new_cash = _safe_float(proposed_spec.get("cash_weight"), orig_cash)
    new_max_single = _safe_float(proposed_spec.get("max_single_weight"), orig_max_single)
    new_top_k = _safe_int(proposed_spec.get("top_k"), orig_top_k)

    # Clip to the same bounds we described in the prompt.
    if new_cash is not None:
        new_cash = max(0.0, min(0.30, new_cash))
    if new_max_single is not None:
        new_max_single = max(0.0, min(0.20, new_max_single))
    if new_top_k is not None:
        new_top_k = max(1, min(30, new_top_k))

    effective_trade_spec = dict(trade_spec)  # shallow copy
    if new_cash is not None:
        effective_trade_spec["cash_weight"] = new_cash
    if new_max_single is not None:
        effective_trade_spec["max_single_weight"] = new_max_single
    if new_top_k is not None:
        effective_trade_spec["top_k"] = new_top_k

    return {
        "context_snapshot": context_snapshot,
        "optimist": optimist,
        "pessimist": pessimist,
        "manager": manager_parsed,
        # This is only a suggestion; the graph can decide whether to use it.
        "effective_trade_spec": effective_trade_spec,
    }
