# src/agents/analyst_agent.py

from typing import Dict, Any
import json

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


def _get_llm() -> ChatOpenAI:
    """
    Return a ChatOpenAI instance for the AnalystAgent.

    Environment:
        - Requires OPENAI_API_KEY to be set.
    """
    return ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0.0,
        # Force the model to return a JSON object
        model_kwargs={"response_format": {"type": "json_object"}},
    )


def _default_analyst_report(raw_text: str = "") -> Dict[str, Any]:
    """
    Fallback report used when JSON parsing fails.
    """
    return {
        "market_regime": "unknown",
        "style_rotation": None,
        "factor_views": {},
        "risk_flags": {
            "high_beta_exposure_risky": False,
            "low_liquidity_risky": False,
            "comment": "Failed to parse JSON from LLM.",
        },
        "style_preference": {
            "primary": "unknown",
            "secondary": None,
            "avoid": [],
        },
        "notes": raw_text,
    }


def _normalize_analyst_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure the analyst_report matches the expected schema and fill
    missing fields with safe defaults.
    """
    normalized: Dict[str, Any] = {}

    # market_regime
    normalized["market_regime"] = str(report.get("market_regime", "unknown"))

    # style_rotation
    sr = report.get("style_rotation", None)
    normalized["style_rotation"] = str(sr) if sr is not None else None

    # factor_views: dict of factor -> {status, comment}
    fv_in = report.get("factor_views", {}) or {}
    fv_out: Dict[str, Any] = {}
    if isinstance(fv_in, dict):
        for f_name, value in fv_in.items():
            if isinstance(value, dict):
                status = str(value.get("status", "unknown"))
                comment = str(value.get("comment", ""))
            else:
                # If the model returned a plain string, wrap it.
                status = "unknown"
                comment = str(value)
            fv_out[str(f_name)] = {
                "status": status,
                "comment": comment,
            }
    normalized["factor_views"] = fv_out

    # risk_flags
    rf_in = report.get("risk_flags", {}) or {}
    normalized["risk_flags"] = {
        "high_beta_exposure_risky": bool(rf_in.get("high_beta_exposure_risky", False)),
        "low_liquidity_risky": bool(rf_in.get("low_liquidity_risky", False)),
        "comment": str(rf_in.get("comment", "")),
    }

    # style_preference
    sp_in = report.get("style_preference", {}) or {}
    normalized["style_preference"] = {
        "primary": str(sp_in.get("primary", "unknown")),
        "secondary": (
            str(sp_in.get("secondary"))
            if sp_in.get("secondary") is not None
            else None
        ),
        "avoid": [str(x) for x in sp_in.get("avoid", [])],
    }

    # notes
    normalized["notes"] = str(report.get("notes", ""))

    return normalized


def run_analyst(summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    AnalystAgent:
    - Input: `summary` produced by SummaryNode.
    - Output: structured `analyst_report` dict.

    Expected output schema:

    {
      "market_regime": "risk_on" | "risk_off" | "sideways" | "unknown",
      "style_rotation": string or null,
      "factor_views": {
        "<factor_name>": {
          "status": "strong_positive_ic" | "positive_ic" | "neutral"
                    | "negative_ic" | "strong_negative_ic" | "noisy"
                    | "unknown",
          "comment": string
        },
        ...
      },
      "risk_flags": {
        "high_beta_exposure_risky": bool,
        "low_liquidity_risky": bool,
        "comment": string
      },
      "style_preference": {
        "primary": "value" | "momentum" | "low_vol" | "quality"
                   | "mixed" | "unknown",
        "secondary": same as primary or null,
        "avoid": [string, ...]
      },
      "notes": string
    }
    """
    llm = _get_llm()

    # Optionally filter out raw price-level columns from the factor list
    meta = summary.get("meta", {})
    factor_cols = meta.get("factor_cols", [])
    raw_price_like = {"prev_close", "open", "high", "low", "close"}
    core_factor_cols = [f for f in factor_cols if f not in raw_price_like]

    # We pass a slightly cleaned version of the summary to the model:
    # - same summary, but with an extra field listing core_factor_cols
    summary_for_llm = {
        **summary,
        "meta": {
            **meta,
            "core_factor_cols": core_factor_cols,
        },
    }

    system_prompt = """
You are a quantitative equity analyst working on the China A-share (STAR 50) universe.

You receive:
- 60-day factor statistics (IC time series, cross-sectional dispersion, etc.).
- A cross-sectional snapshot of factor z-scores and quantiles for each stock.
- Simple market index stats (STAR50, CSI, HS300).

Your tasks:
1) Identify the current market regime: "risk_on", "risk_off", or "sideways".
2) For each factor in meta.core_factor_cols, provide a structured view:
   - status: one of
       "strong_positive_ic", "positive_ic", "neutral",
       "negative_ic", "strong_negative_ic", "noisy", "unknown"
   - comment: a short, specific explanation.
3) Highlight key risk flags:
   - high_beta_exposure_risky (bool)
   - low_liquidity_risky (bool)
   - comment: short explanation.
4) Summarize style preference:
   - primary: one of "value", "momentum", "low_vol", "quality", "mixed", "unknown"
   - secondary: same domain or null
   - avoid: list of things to avoid, e.g. ["high_beta", "illiquid"].
5) Add a short notes field for any extra comments.

IMPORTANT:
- Respond ONLY with a single JSON object.
- The JSON MUST strictly match this schema:

{
  "market_regime": "risk_on" | "risk_off" | "sideways" | "unknown",
  "style_rotation": string or null,
  "factor_views": {
    "<factor_name>": {
      "status": "strong_positive_ic" | "positive_ic" | "neutral"
                | "negative_ic" | "strong_negative_ic" | "noisy"
                | "unknown",
      "comment": string
    }
  },
  "risk_flags": {
    "high_beta_exposure_risky": bool,
    "low_liquidity_risky": bool,
    "comment": string
  },
  "style_preference": {
    "primary": "value" | "momentum" | "low_vol" | "quality"
               | "mixed" | "unknown",
    "secondary": "value" | "momentum" | "low_vol" | "quality"
                 | "mixed" | "unknown" | null,
    "avoid": [string, ...]
  },
  "notes": string
}

Do NOT add extra top-level keys or change the structure.
""".strip()

    human_prompt = (
        "Here is the 60-day factor summary for the current window.\n"
        "Use it to infer market_regime, factor_views (for each factor in "
        "meta.core_factor_cols), risk_flags, style_preference, and notes.\n\n"
        f"{json.dumps(summary_for_llm, ensure_ascii=False)}"
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]

    response = llm.invoke(messages)
    raw_text = response.content

    # In JSON mode, content should already be a JSON string.
    # We still keep a small safeguard.
    raw_text = raw_text.strip()
    if raw_text.startswith("```"):
        lines = raw_text.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        raw_text = "\n".join(lines).strip()

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        # If parsing fails, fall back to a safe default.
        return _default_analyst_report(raw_text)

    # Normalize to our schema and fill defaults.
    return _normalize_analyst_report(parsed)
