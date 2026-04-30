# src/experiment/run_ab_20d.py
from __future__ import annotations

import os
import re
import json
import ast
import subprocess
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

import pandas as pd


# ----------------------------
# Paths (adjust if needed)
# ----------------------------
SIGNALS_BASE = os.environ.get("SIGNALS_BASE", "data/processed/signals.parquet")
SIGNALS_FUND = os.environ.get("SIGNALS_FUND", "data/processed/signals_fund.parquet")

OUT_DIR = os.environ.get("AB_OUT_DIR", "data/processed/ab_20d")
os.makedirs(OUT_DIR, exist_ok=True)

OUT_CSV = os.path.join(OUT_DIR, "ab_20d_results.csv")
OUT_JSON = os.path.join(OUT_DIR, "ab_20d_results.json")


# ----------------------------
# Helpers: parsing stdout
# ----------------------------
@dataclass
class RunResult:
    variant: str  # "base" or "fund"
    date: str
    ok: bool
    evaluation: Dict[str, Any]
    diagnostics: Dict[str, Any]
    strategy_spec: Dict[str, Any]
    top5: Optional[pd.DataFrame]
    raw_tail: str  # keep last N chars for debugging when parse fails


def _safe_literal_eval_dict(text: str) -> Optional[Dict[str, Any]]:
    """
    Stage1_graph prints python dict with single quotes.
    We parse with ast.literal_eval (safe for literals).
    """
    try:
        obj = ast.literal_eval(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        return None
    return None


def _extract_block(stdout: str, header: str) -> Optional[str]:
    """
    Extract the dict literal after a header line like:
    "[Stage-1 Demo] Evaluation:"
    followed by a python dict printed on the next line(s).

    We find the first "{" after header and then attempt to match a balanced dict.
    """
    idx = stdout.find(header)
    if idx < 0:
        return None
    sub = stdout[idx + len(header):]
    brace = sub.find("{")
    if brace < 0:
        return None
    sub = sub[brace:]

    # Try to capture a balanced {...} block.
    depth = 0
    end = None
    for i, ch in enumerate(sub):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end is None:
        return None
    return sub[:end]


def _extract_top5_table(stdout: str) -> Optional[pd.DataFrame]:
    """
    Parse the printed top-5 table block, e.g.
    [Stage-1 Demo] Top-5 ranking:
                date   stock_id     score  rank
    2968  2022-09-23  688009.SH  1.935993     1
    ...

    We'll parse it with pandas.read_fwf.
    """
    header = "[Stage-1 Demo] Top-5 ranking:"
    idx = stdout.find(header)
    if idx < 0:
        return None
    sub = stdout[idx + len(header):].strip("\n")
    # Stop at the next "[Stage-1 Demo]" marker
    next_marker = sub.find("[Stage-1 Demo]")
    block = sub if next_marker < 0 else sub[:next_marker]
    lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
    if len(lines) < 3:
        return None

    # Keep only table lines until a blank line or another marker
    table_lines = []
    for ln in lines:
        if ln.startswith("[Stage-1 Demo]"):
            break
        table_lines.append(ln)
    if len(table_lines) < 2:
        return None

    from io import StringIO
    try:
        df = pd.read_fwf(StringIO("\n".join(table_lines)))
        return df
    except Exception:
        return None


def _parse_stage1_stdout(stdout: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[pd.DataFrame]]:
    """
    Returns: evaluation_dict, diagnostics_dict, strategy_spec_dict, top5_df
    """
    eval_block = _extract_block(stdout, "[Stage-1 Demo] Evaluation:")
    evaluation = _safe_literal_eval_dict(eval_block) if eval_block else None

    strat_block = _extract_block(stdout, "[Stage-1 Demo] Strategy spec:")
    strategy_spec = _safe_literal_eval_dict(strat_block) if strat_block else None

    # ranking_diagnostics: your ranking_node now returns it,
    # but stage1_graph must print it. We'll look for it in stdout.
    diag_block = _extract_block(stdout, "ranking_diagnostics")  # flexible anchor
    diagnostics = _safe_literal_eval_dict(diag_block) if diag_block else None

    top5 = _extract_top5_table(stdout)

    return (
        evaluation or {},
        diagnostics or {},
        strategy_spec or {},
        top5,
    )


# ----------------------------
# Running one day
# ----------------------------
def _run_one_day(signals_path: str, date: str) -> str:
    """
    Calls your existing Stage1 entrypoint:
      python -m src.graphs.stage1_graph
    We pass date + signals_path via environment variables so you don't need to
    refactor a lot of code.

    REQUIRED: make stage1_graph read these if present:
      STAGE1_DATE=YYYY-MM-DD
      STAGE1_SIGNALS_PATH=/path/to/signals.parquet
    """
    env = os.environ.copy()
    env["STAGE1_DATE"] = date
    env["STAGE1_SIGNALS_PATH"] = signals_path

    # You can also set deterministic seeds if needed:
    env["PYTHONHASHSEED"] = env.get("PYTHONHASHSEED", "0")

    proc = subprocess.run(
        ["python", "-m", "src.graphs.stage1_graph"],
        capture_output=True,
        text=True,
        env=env,
    )
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    if proc.returncode != 0:
        # Still return combined output for debugging
        return stdout + "\n\n[STDERR]\n" + stderr
    return stdout


# ----------------------------
# Date selection (20 overlapping dates)
# ----------------------------
def _get_overlapping_dates(base_path: str, fund_path: str, n_days: int = 20, offset: int = 10) -> List[str]:
    """
    Pick last n_days from intersection of available dates.
    Uses only 'date' column to be fast.
    """
    dfb = pd.read_parquet(base_path, columns=["date"])
    dff = pd.read_parquet(fund_path, columns=["date"])

    db = pd.to_datetime(dfb["date"]).dt.normalize().dropna().unique()
    df = pd.to_datetime(dff["date"]).dt.normalize().dropna().unique()

    common = sorted(set(db).intersection(set(df)))
    if len(common) < n_days + offset:
        raise ValueError(f"Not enough overlapping dates: only {len(common)} common, need {n_days + offset}.")

    # take the most recent n_days (or adjust to your preference)
    chosen = common[-(n_days + offset):-offset]
    return [pd.Timestamp(x).strftime("%Y-%m-%d") for x in chosen]


# ----------------------------
# Main experiment
# ----------------------------
def run_ab_20d(n_days: int = 20) -> pd.DataFrame:
    dates = _get_overlapping_dates(SIGNALS_BASE, SIGNALS_FUND, n_days=n_days, offset=10)

    print("========== A/B 20D EXPERIMENT ==========")
    print(f"[INFO] base signals : {SIGNALS_BASE}")
    print(f"[INFO] fund signals : {SIGNALS_FUND}")
    print(f"[INFO] days         : {len(dates)}")
    print(f"[INFO] date range   : {dates[0]} -> {dates[-1]}")
    print("=======================================\n")

    rows: List[Dict[str, Any]] = []
    results_json: Dict[str, Any] = {"config": {"n_days": n_days, "dates": dates}, "runs": []}

    for i, d in enumerate(dates, 1):
        for variant, path in [("base", SIGNALS_BASE), ("fund", SIGNALS_FUND)]:
            print(f"\n---- [{i:02d}/{len(dates)}] {d} | {variant} ----")

            out = _run_one_day(path, d)
            tail = out[-4000:]  # last 4k chars for debugging

            evaluation, diagnostics, strategy_spec, top5 = _parse_stage1_stdout(out)

            ok = bool(evaluation)
            if not ok:
                print("[WARN] Failed to parse Evaluation dict from stdout.")
                print("[HINT] Ensure stage1_graph prints '[Stage-1 Demo] Evaluation:' followed by a dict.")
                print("[TAIL]\n" + tail)

            # Core metrics
            ic_p = evaluation.get("ic_pearson", None)
            ic_s = evaluation.get("ic_spearman", None)
            q_spread = evaluation.get("q_spread_Q5_Q1", None)
            port_ret = evaluation.get("portfolio_ret_1_5", None)
            n_valid = evaluation.get("n_valid", None)

            # Explainability (ranking_diagnostics)
            avg_used = diagnostics.get("avg_used_factors", None)
            med_used = diagnostics.get("median_used_factors", None)
            avg_cov_ratio = diagnostics.get("avg_coverage_ratio", None)
            pct_gated = diagnostics.get("pct_gated_by_min_factors", None)
            n_active = diagnostics.get("n_factors_active_today", None)
            n_drop = diagnostics.get("n_factors_dropped_low_cov", None)

            # Print an explainable one-liner
            print(
                f"[METRICS] IC(p/s)=({ic_p},{ic_s}) | Qspread={q_spread} | "
                f"port_ret={port_ret} | n_valid={n_valid}"
            )
            print(
                f"[EXPLAIN] avg_used={avg_used} (med={med_used}) | "
                f"avg_cov_ratio={avg_cov_ratio} | gated%={pct_gated} | "
                f"active_factors={n_active} | dropped_lowcov={n_drop}"
            )

            # Print selected factors & weights for report traceability
            if strategy_spec:
                sel = strategy_spec.get("selected_factors", [])
                wts = strategy_spec.get("factor_weights", {})
                print(f"[STRATEGY] selected_factors ({len(sel)}): {sel}")
                # compact weights
                if isinstance(wts, dict) and wts:
                    topw = sorted(wts.items(), key=lambda x: -abs(float(x[1])))[:10]
                    print(f"[STRATEGY] top weights: {topw}")

            # Print top-5 holdings snapshot (useful for narrative)
            if top5 is not None and not top5.empty:
                print("[TOP5]\n" + top5.to_string(index=False))

            # Store row
            row = {
                "date": d,
                "variant": variant,
                "ok": ok,
                "ic_pearson": ic_p,
                "ic_spearman": ic_s,
                "q_spread_Q5_Q1": q_spread,
                "portfolio_ret_1_5": port_ret,
                "n_valid": n_valid,
                "avg_used_factors": avg_used,
                "median_used_factors": med_used,
                "avg_coverage_ratio": avg_cov_ratio,
                "pct_gated_by_min_factors": pct_gated,
                "n_factors_active_today": n_active,
                "n_factors_dropped_low_cov": n_drop,
            }
            rows.append(row)

            results_json["runs"].append(
                {
                    "variant": variant,
                    "date": d,
                    "ok": ok,
                    "evaluation": evaluation,
                    "ranking_diagnostics": diagnostics,
                    "strategy_spec": strategy_spec,
                    "stdout_tail": tail,
                }
            )

    df = pd.DataFrame(rows).sort_values(["date", "variant"]).reset_index(drop=True)

    # A/B summary
    print("\n========== SUMMARY ==========")
    for metric in ["ic_spearman", "q_spread_Q5_Q1", "portfolio_ret_1_5", "avg_used_factors", "avg_coverage_ratio"]:
        print(f"\n[SUMMARY] {metric}")
        s = df.pivot_table(index="date", columns="variant", values=metric, aggfunc="mean")
        s["fund_minus_base"] = s.get("fund", pd.NA) - s.get("base", pd.NA)
        print(s.to_string())

        # aggregate
        agg = {
            "base_mean": float(pd.to_numeric(df[df["variant"] == "base"][metric], errors="coerce").mean()),
            "fund_mean": float(pd.to_numeric(df[df["variant"] == "fund"][metric], errors="coerce").mean()),
        }
        agg["fund_minus_base_mean"] = agg["fund_mean"] - agg["base_mean"]
        print(f"[AGG] {agg}")

    # Save
    df.to_csv(OUT_CSV, index=False)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results_json, f, ensure_ascii=False, indent=2)

    print("\n[OK] Saved:")
    print(f"  - {OUT_CSV}")
    print(f"  - {OUT_JSON}")
    return df


if __name__ == "__main__":
    run_ab_20d(n_days=20)
