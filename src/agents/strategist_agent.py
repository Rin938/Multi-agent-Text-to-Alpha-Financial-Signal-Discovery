# src/agents/strategist_agent.py

from typing import Dict, Any, List
import json

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


def _get_llm() -> ChatOpenAI:
    """
    Return a ChatOpenAI instance for the StrategistAgent.

    Environment:
        - Requires OPENAI_API_KEY to be set.
    """
    return ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.0,
        model_kwargs={"response_format": {"type": "json_object"}},
    )


def _default_strategy_spec() -> Dict[str, Any]:
    """
    Fallback strategy when the LLM output cannot be parsed.
    Use a simple momentum + low-vol combination as a safe default.
    """
    selected = ["MOM_60_5", "LowVol_60"]
    weights = {"MOM_60_5": 0.6, "LowVol_60": 0.4}
    return {
        "selected_factors": selected,
        "factor_weights": weights,
        "scoring_direction": "higher_is_better",
        "notes": "Default strategy: simple momentum + low-vol blend.",
    }


def _normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """
    Normalize factor weights to have L1 norm = 1 (sum of abs(weights) = 1).

    This ensures stability even if the LLM outputs arbitrary magnitudes.
    """
    if not weights:
        return {}
    total = sum(abs(v) for v in weights.values())
    if total == 0:
        # If all weights are 0, keep them as-is
        return weights
    return {k: float(v) / total for k, v in weights.items()}


def _normalize_strategy_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure the strategy_spec matches the expected schema and fill
    missing fields with safe defaults.
    """
    selected = spec.get("selected_factors", []) or []
    if not isinstance(selected, list):
        selected = []

    fw_in = spec.get("factor_weights", {}) or {}
    if not isinstance(fw_in, dict):
        fw_in = {}
    # Keep only weights for selected factors
    fw_in = {str(k): abs(float(v)) for k, v in fw_in.items() if k in selected}
    fw_out = _normalize_weights(fw_in)

    scoring_direction = spec.get("scoring_direction", "higher_is_better")
    if scoring_direction not in ["higher_is_better"]:
        scoring_direction = "higher_is_better"

    notes = spec.get("notes", "")
    notes = str(notes)

    return {
        "selected_factors": selected,
        "factor_weights": fw_out,
        "scoring_direction": scoring_direction,
        "notes": notes,
    }


def run_strategist(summary: Dict[str, Any], analyst_report: Dict[str, Any]) -> Dict[str, Any]:
    """
    StrategistAgent:
    - Input:
        - `summary`: output of SummaryNode
        - `analyst_report`: output of AnalystAgent
    - Output:
        - `strategy_spec`: dict with fields:
            {
              "selected_factors": [str, ...],
              "factor_weights": {factor_name: float},
              "scoring_direction": "higher_is_better",
              "notes": str
            }

    The idea:
      - Use factor_stats (IC mean/std) and analyst_report.factor_views/status
        to choose 3-8 core factors.
      - Assign intuitive long/short signs and relative magnitudes.
    """
    llm = _get_llm()

    factor_stats = summary.get("factor_stats", {})
    meta = summary.get("meta", {})
    factor_cols = meta.get("factor_cols", [])
    core_factor_cols = meta.get("core_factor_cols", factor_cols)

    factor_views = analyst_report.get("factor_views", {})
    market_regime = analyst_report.get("market_regime", "unknown")
    style_pref = analyst_report.get("style_preference", {})
    notes = analyst_report.get("notes", "")

    # Build a compact payload to help the LLM reason
    payload = {
        "factor_stats": factor_stats,
        "core_factor_cols": core_factor_cols,
        "factor_views": factor_views,
        "market_regime": market_regime,
        "style_preference": style_pref,
        "analyst_notes": notes,
    }

    system_prompt = """
You are a quantitative equity strategist managing a long-only China A-share (STAR 50) portfolio.

You receive:
- 60-day factor statistics (IC mean/std, cross-sectional std).
- An analyst report with factor views and style preferences.

Your tasks:
1) Choose a small and coherent set of **core factors** from `core_factor_cols`.
   - You MUST select **5 to 8** factors.
   - Chosen factors should be consistent with factor IC patterns, factor_views.status,
     market_regime, and style_preference.

2) Assign a weight to each selected factor:
   - Weights MUST be non-negative (>= 0).
   - Larger weight = stronger conviction / higher importance.
   - Do NOT encode factor direction (higher/lower is better) in the sign.
   - Factor direction (higher-is-better or lower-is-better) is handled
     by a deterministic factor direction map at execution time.
   - Magnitudes do not need to sum to 1 (they will be normalized afterwards).
   - But weights must reflect relative conviction (e.g., strong IC → larger weight).

3) Ensure consistency with the market environment:
   - Risk-on: allow stronger momentum / size / beta.
   - Risk-off: prefer low-vol / quality / defensive factors.

You MUST respond with a JSON object following this schema:

{
  "selected_factors": [
    "<factor_name_1>",
    "<factor_name_2>",
    ...
  ],
  "factor_weights": {
    "<factor_name_1>": float,
    "<factor_name_2>": float
  },
  "scoring_direction": "higher_is_better",
  "notes": "short explanation of the overall logic"
}

Constraints:
- 5 to 8 selected factors.
- factor_weights MUST correspond 1-to-1 with selected_factors.
- Do NOT add extra fields.
- This is a cross-sectional scoring model where higher score = more attractive stock.
""".strip()


    human_prompt = (
        "Here is the 60-day factor summary and the analyst report.\n"
        "Design a cross-sectional factor scoring model consistent with them.\n\n"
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
        # Fallback to a safe default
        return _default_strategy_spec()

    spec = _normalize_strategy_spec(parsed)

    # If the LLM somehow produces an empty spec, fall back
    if not spec["selected_factors"] or not spec["factor_weights"]:
        return _default_strategy_spec()

    return spec
