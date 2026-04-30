from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.graphs.stage1_graph import app


DEFAULT_ANCHOR_DATES = [
    "2023-02-28",
    "2023-10-30",
    "2025-02-28",
    "2025-04-30",
]


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_jsonable(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj, tuple):
        return [to_jsonable(x) for x in obj]
    return str(obj)


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, ensure_ascii=False, indent=2)


def load_panel(path: str | Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "date" not in df.columns:
        raise ValueError(f"`date` column not found in {path}")
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def load_registry_universe_map(registry_path: Optional[str | Path]) -> Optional[Dict[pd.Timestamp, List[str]]]:
    """
    Optional:
    If provided, restrict Stage1 cross-section on each anchor date
    to the same stock universe used by Stage2 text registry surface.
    """
    if registry_path is None:
        return None

    reg = pd.read_parquet(registry_path).copy()
    if "date" not in reg.columns or "stock_id" not in reg.columns:
        raise ValueError("registry must contain columns: date, stock_id")

    reg["date"] = pd.to_datetime(reg["date"]).dt.normalize()

    out: Dict[pd.Timestamp, List[str]] = {}
    for d, g in reg.groupby("date"):
        out[pd.Timestamp(d)] = sorted(g["stock_id"].astype(str).unique().tolist())
    return out


def build_window_and_today(
    signal_df: pd.DataFrame,
    anchor_date: pd.Timestamp,
    *,
    lookback_days: int = 60,
    allowed_stock_ids: Optional[List[str]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build:
      - window_data: last `lookback_days` trading days ending at t (inclusive)
      - today_cross_section: cross-section at t
    """
    signal_df = signal_df.sort_values(["date", "stock_id"]).copy()
    unique_dates = sorted(pd.to_datetime(signal_df["date"]).dt.normalize().unique())

    t = pd.Timestamp(anchor_date).normalize()
    if t not in set(unique_dates):
        raise ValueError(
            f"anchor_date={t.strftime('%Y-%m-%d')} not found in signals. "
            f"available range: {unique_dates[0]} -> {unique_dates[-1]}"
        )

    idx = unique_dates.index(t)
    if idx + 1 < lookback_days:
        raise ValueError(
            f"Not enough history for {t.strftime('%Y-%m-%d')}: "
            f"need {lookback_days} trading days inclusive."
        )

    win_dates = unique_dates[idx - lookback_days + 1 : idx + 1]
    window_data = signal_df[signal_df["date"].isin(win_dates)].copy()
    today_cross_section = signal_df[signal_df["date"] == t].copy()

    if allowed_stock_ids is not None:
        allowed = set(map(str, allowed_stock_ids))
        window_data = window_data[window_data["stock_id"].astype(str).isin(allowed)].copy()
        today_cross_section = today_cross_section[today_cross_section["stock_id"].astype(str).isin(allowed)].copy()

    if today_cross_section.empty:
        raise ValueError(f"today_cross_section empty on {t.strftime('%Y-%m-%d')} after filtering.")

    return window_data, today_cross_section


def run_single_date(
    *,
    anchor_date: str,
    signal_df: pd.DataFrame,
    index_panel: pd.DataFrame,
    baseline_name: str,
    allowed_stock_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    t = pd.Timestamp(anchor_date).normalize()

    window_data, today_cross_section = build_window_and_today(
        signal_df=signal_df,
        anchor_date=t,
        lookback_days=60,
        allowed_stock_ids=allowed_stock_ids,
    )

    # index_panel can be full history <= t; summary node will decide what it needs
    index_slice = index_panel[index_panel["date"] <= t].copy()

    init_state = {
        "date": t,
        "window_data": window_data,
        "today_cross_section": today_cross_section,
        "index_panel": index_slice,
    }

    final_state = app.invoke(init_state)

    ranking = final_state.get("ranking")
    if ranking is None or len(ranking) == 0:
        raise ValueError(f"No ranking returned for {baseline_name} @ {anchor_date}")

    ranking = ranking.copy()
    ranking["date"] = pd.to_datetime(ranking["date"]).dt.normalize()
    ranking["baseline"] = baseline_name

    result = {
        "date": t,
        "baseline": baseline_name,
        "n_window_rows": int(len(window_data)),
        "n_today_names": int(today_cross_section["stock_id"].nunique()),
        "ranking": ranking[["date", "stock_id", "score", "rank", "baseline"]].copy(),
        "summary": final_state.get("summary"),
        "analyst_report": final_state.get("analyst_report"),
        "strategy_spec": final_state.get("strategy_spec"),
        "ranking_diagnostics": final_state.get("ranking_diagnostics"),
        "trade_spec": final_state.get("trade_spec"),
        "risk_report": final_state.get("risk_report"),
        "evaluation": final_state.get("evaluation"),
    }
    return result


def export_baseline(
    *,
    baseline_name: str,
    signals_path: str | Path,
    index_panel_path: str | Path,
    output_dir: str | Path,
    anchor_dates: List[str],
    registry_path: Optional[str | Path] = None,
) -> None:
    output_dir = ensure_dir(output_dir)
    signal_df = load_panel(signals_path)
    index_panel = load_panel(index_panel_path)
    universe_map = load_registry_universe_map(registry_path)

    ranking_rows = []
    trace_records = []
    summary_rows = []

    print(f"\n========== baseline={baseline_name} ==========")
    print(f"signals_path={signals_path}")

    for d in anchor_dates:
        t = pd.Timestamp(d).normalize()
        allowed_stock_ids = universe_map.get(t, None) if universe_map is not None else None

        print(f"[RUN] baseline={baseline_name} date={t.strftime('%Y-%m-%d')}")

        result = run_single_date(
            anchor_date=d,
            signal_df=signal_df,
            index_panel=index_panel,
            baseline_name=baseline_name,
            allowed_stock_ids=allowed_stock_ids,
        )

        ranking_rows.append(result["ranking"])

        strategy_spec = result.get("strategy_spec") or {}
        diagnostics = result.get("ranking_diagnostics") or {}
        evaluation = result.get("evaluation") or {}

        trace_records.append(
            {
                "date": d,
                "baseline": baseline_name,
                "summary": result.get("summary"),
                "analyst_report": result.get("analyst_report"),
                "strategy_spec": strategy_spec,
                "ranking_diagnostics": diagnostics,
                "trade_spec": result.get("trade_spec"),
                "risk_report": result.get("risk_report"),
                "evaluation": evaluation,
            }
        )

        summary_rows.append(
            {
                "date": d,
                "baseline": baseline_name,
                "n_today_names": result["n_today_names"],
                "n_window_rows": result["n_window_rows"],
                "selected_factors": ", ".join(strategy_spec.get("selected_factors", [])),
                "strategy_notes": strategy_spec.get("notes"),
                "avg_used_factors": diagnostics.get("avg_used_factors"),
                "avg_coverage_ratio": diagnostics.get("avg_coverage_ratio"),
                "n_factors_active_today": diagnostics.get("n_factors_active_today"),
                "n_factors_dropped_low_cov": diagnostics.get("n_factors_dropped_low_cov"),
                "ic_pearson": evaluation.get("ic_pearson"),
                "ic_spearman": evaluation.get("ic_spearman"),
                "q_spread_Q5_Q1": evaluation.get("q_spread_Q5_Q1"),
                "portfolio_ret_1_5": evaluation.get("portfolio_ret_1_5"),
            }
        )

    ranking_panel = pd.concat(ranking_rows, axis=0, ignore_index=True)
    ranking_panel = ranking_panel.sort_values(["date", "rank", "stock_id"]).reset_index(drop=True)

    ranking_path = output_dir / f"stage1_rank_panel_{baseline_name}.parquet"
    trace_path = output_dir / f"stage1_trace_{baseline_name}.json"
    summary_path = output_dir / f"stage1_run_summary_{baseline_name}.csv"

    ranking_panel.to_parquet(ranking_path, index=False)
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding="utf-8-sig")
    save_json(trace_records, trace_path)

    print(f"[SAVED] {ranking_path}")
    print(f"[SAVED] {summary_path}")
    print(f"[SAVED] {trace_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export Stage1 rankings for Mode A anchor dates.")

    parser.add_argument(
        "--signals-path",
        type=str,
        required=True,
        help="Path to signals.parquet or signals_fund.parquet",
    )
    parser.add_argument(
        "--baseline-name",
        type=str,
        required=True,
        choices=["signals", "signals_fund"],
        help="Name used in output filenames",
    )
    parser.add_argument(
        "--index-panel-path",
        type=str,
        default="data/processed/index_panel.parquet",
        help="Path to index_panel.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/stage2/mode_a_time_subset",
        help="Directory for exported ranking and trace files",
    )
    parser.add_argument(
        "--registry-path",
        type=str,
        default=None,
        help=(
            "Optional path to stock_day_doc_registry_time_subset.parquet. "
            "If given, Stage1 cross-section on each anchor date will be filtered "
            "to the same stock universe as Stage2."
        ),
    )
    parser.add_argument(
        "--anchor-dates",
        type=str,
        nargs="*",
        default=DEFAULT_ANCHOR_DATES,
        help="Anchor dates, e.g. 2022-06-30 2023-02-28 ...",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    export_baseline(
        baseline_name=args.baseline_name,
        signals_path=args.signals_path,
        index_panel_path=args.index_panel_path,
        output_dir=args.output_dir,
        anchor_dates=args.anchor_dates,
        registry_path=args.registry_path,
    )


if __name__ == "__main__":
    main()

