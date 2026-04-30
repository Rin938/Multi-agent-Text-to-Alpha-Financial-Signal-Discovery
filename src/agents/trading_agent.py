# src/agents/trading_agent.py

from typing import Dict, Any
import json

import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


def _get_llm() -> ChatOpenAI:
    """
    Return a ChatOpenAI instance for the TradingAgent.

    Requires OPENAI_API_KEY in the environment.
    """
    return ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.0,
        model_kwargs={"response_format": {"type": "json_object"}},
    )


def _default_trade_spec() -> Dict[str, Any]:
    """
    Fallback trade spec when JSON parsing fails or output is empty.
    Simple and conservative: equal-weight top 15, fully invested.
    """
    return {
        "top_k": 15,
        "weighting_scheme": "equal_weight",
        "max_single_weight": 0.1,
        "min_single_weight": 0.0,
        "cash_weight": 0.0,
        "notes": "Default: equal weight top 15 names, fully invested.",
    }


def _normalize_trade_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure the trade_spec matches the expected schema and fill missing
    fields with safe defaults.
    """
    # top_k: integer between 10 and 25
    top_k = spec.get("top_k", 15)
    try:
        top_k = int(top_k)
    except (TypeError, ValueError):
        top_k = 15
    top_k = max(10, min(25, top_k))

    # weighting_scheme: allowed enums
    weighting_scheme = spec.get("weighting_scheme", "equal_weight")
    allowed_schemes = {
        "equal_weight",
        "score_proportional",
        "concentrated_top_half",
    }
    if weighting_scheme not in allowed_schemes:
        weighting_scheme = "equal_weight"

    # max_single_weight: float in [0, 0.2]
    max_w = spec.get("max_single_weight", 0.1)
    try:
        max_w = float(max_w)
    except (TypeError, ValueError):
        max_w = 0.1
    max_w = max(0.0, min(0.2, max_w))

    # min_single_weight: float in [0, max_w]
    min_w = spec.get("min_single_weight", 0.0)
    try:
        min_w = float(min_w)
    except (TypeError, ValueError):
        min_w = 0.0
    min_w = max(0.0, min(min_w, max_w))

    # cash_weight: float in [0, 0.3]
    cash_w = spec.get("cash_weight", 0.0)
    try:
        cash_w = float(cash_w)
    except (TypeError, ValueError):
        cash_w = 0.0
    cash_w = max(0.0, min(0.3, cash_w))

    notes = str(spec.get("notes", ""))

    return {
        "top_k": top_k,
        "weighting_scheme": weighting_scheme,
        "max_single_weight": max_w,
        "min_single_weight": min_w,
        "cash_weight": cash_w,
        "notes": notes,
    }


def run_trading_agent(
    ranking: pd.DataFrame,
    analyst_report: Dict[str, Any],
    strategy_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """
    TradingAgent:
    - Input:
        - ranking: DataFrame with columns [date, stock_id, score, rank],
          sorted by rank ascending (1 = best).
        - analyst_report: output from AnalystAgent.
        - strategy_spec: output from StrategistAgent.
    - Output:
        - trade_spec: {
            "top_k": int (10~25),
            "weighting_scheme": "equal_weight" | "score_proportional" | "concentrated_top_half",
            "max_single_weight": float in [0, 0.2],
            "min_single_weight": float in [0, max_single_weight],
            "cash_weight": float in [0, 0.3],
            "notes": str
          }

    The goal is to design a *rule-based* portfolio construction plan,
    not explicit per-stock weights.
    """
    llm = _get_llm()

    # Take only the top part of the ranking to keep the prompt compact.
    # We do not send factor values here, just rank and score.
    ranking = ranking.sort_values("rank")
    top_view = ranking.head(30)[["stock_id", "score", "rank"]]

    # Extract a few key fields from analyst and strategist
    style_pref = analyst_report.get("style_preference", {})
    risk_flags = analyst_report.get("risk_flags", {})
    market_regime = analyst_report.get("market_regime", "unknown")

    selected_factors = strategy_spec.get("selected_factors", [])
    factor_weights = strategy_spec.get("factor_weights", {})

    payload = {
        "top_ranking_snapshot": top_view.to_dict(orient="records"),
        "market_regime": market_regime,
        "style_preference": style_pref,
        "risk_flags": risk_flags,
        "selected_factors": selected_factors,
        "factor_weights": factor_weights,
    }

    system_prompt = """
You are a portfolio manager trading a long-only China A-share (STAR 50) strategy.

Upstream components have already:
- Built factor scores for each stock.
- Ranked stocks cross-sectionally (rank 1 = most attractive).
- Provided an analyst report with market regime, style preferences, and risk flags.
- Provided a strategist report with selected factors and their weights.

Your job:
- You do NOT set per-stock weights directly.
- Instead, you design a *rule-based* portfolio construction plan
  using only the following levers:
  - top_k: how many top-ranked names to include (between 10 and 25).
  - weighting_scheme: one of
      "equal_weight",
      "score_proportional",
      "concentrated_top_half".
  - max_single_weight: upper bound per stock (0.0 to 0.2).
  - min_single_weight: lower bound per stock (0.0 to max_single_weight).
  - cash_weight: total cash fraction (0.0 to 0.3).

Interpretation of schemes:
- "equal_weight":
    All selected names (top_k) get the same weight (subject to bounds).
- "score_proportional":
    Weights are proportional to the normalized score among the top_k,
    still respecting max_single_weight/min_single_weight.
- "concentrated_top_half":
    Among the top_k, the top half by rank get higher weights than the bottom half.
    This is more aggressive / concentrated.

You MUST respond with a single JSON object of this schema:

{
  "top_k": int,  // 10 <= top_k <= 25
  "weighting_scheme": "equal_weight" | "score_proportional" | "concentrated_top_half",
  "max_single_weight": float,  // in [0.0, 0.2]
  "min_single_weight": float,  // in [0.0, max_single_weight]
  "cash_weight": float,        // in [0.0, 0.3]
  "notes": "short explanation"
}

Guidance:
- In a risk-off regime with liquidity risk or high volatility:
    - prefer slightly larger top_k,
    - use "equal_weight" or moderate "score_proportional",
    - keep max_single_weight lower (e.g. <= 0.1),
    - consider small cash_weight (e.g. 0.0 to 0.1).
- In a strong risk-on regime:
    - you may choose smaller top_k,
    - use "score_proportional" or "concentrated_top_half",
    - allow higher max_single_weight (up to 0.15~0.2),
    - cash_weight can be 0.0.

Do NOT add extra top-level keys and do NOT output any explanation outside the JSON.
""".strip()

    human_prompt = (
        "Here is the current ranking snapshot and upstream context.\n"
        "Design a rule-based trade_spec for today's portfolio construction.\n\n"
        f"PAYLOAD:\n{json.dumps(payload, ensure_ascii=False)}"
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    response = llm.invoke(messages)
    raw_text = response.content.strip()

    if raw_text.startswith("```"):
        lines = raw_text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        raw_text = "\n".join(lines).strip()

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return _default_trade_spec()

    spec = _normalize_trade_spec(parsed)

    # Safety: if something degenerated, fall back
    if spec["top_k"] <= 0:
        return _default_trade_spec()

    return spec
