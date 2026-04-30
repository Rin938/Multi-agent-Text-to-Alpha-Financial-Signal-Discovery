# src/graphs/run_stage1_windows.py

"""
Run the Stage-1 graph on multiple dates to sanity-check the full pipeline.

This script:
- Loads the full factor_panel (signals.parquet) and index_panel.
- Picks a few dates near the end of the sample (skipping early days).
- For each date, builds a 60-day rolling window and today's cross-section.
- Invokes the Stage-1 app and collects evaluation metrics.
"""

from typing import List, Dict, Any

import pandas as pd

from src.graphs.stage1_graph import app   # global LangGraph app from stage1_graph
from src.graphs.stage1_graph import Stage1State  # for type hinting (optional)


def load_panels() -> Dict[str, pd.DataFrame]:
    """
    Load factor and index panels from processed Parquet files.
    Adjust paths if you moved the files.
    """
    factor_panel = pd.read_parquet("data/processed/signals.parquet")
    index_panel = pd.read_parquet("data/processed/index_panel.parquet")

    factor_panel["date"] = pd.to_datetime(factor_panel["date"])
    index_panel["date"] = pd.to_datetime(index_panel["date"])

    # Sort by date to be safe
    factor_panel = factor_panel.sort_values("date")
    index_panel = index_panel.sort_values("date")

    return {"factor_panel": factor_panel, "index_panel": index_panel}


def pick_late_dates(
    factor_panel: pd.DataFrame,
    n_windows: int = 20,
    skip_first_trading_days: int = 120,
    min_forward_days: int = 5,
) -> List[pd.Timestamp]:
    """
    Choose a small set of dates in the later part of the sample.

    Constraints:
    - Skip the first `skip_first_trading_days` trading days to avoid missing
      long-lookback factors (e.g. 60d beta, 60d low vol).
    - Also skip the last `min_forward_days` trading days, because we need
      future returns (e.g. t+1→t+5) for evaluation.
    - Take the last `n_windows` dates from the remaining list.
    """
    all_dates = sorted(pd.to_datetime(factor_panel["date"].unique()))

    if len(all_dates) <= skip_first_trading_days + n_windows + min_forward_days:
        effective_tail_cut = min_forward_days if len(all_dates) > min_forward_days else 0
        usable = all_dates[:-effective_tail_cut] if effective_tail_cut > 0 else all_dates
        return [pd.Timestamp(d) for d in usable[-n_windows:]]

    usable_dates = all_dates[skip_first_trading_days : len(all_dates) - min_forward_days]

    if len(usable_dates) <= 0:
        return []

    late_dates = usable_dates[-n_windows:]
    return [pd.Timestamp(d) for d in late_dates]


def build_window_for_date(
    factor_panel: pd.DataFrame,
    date: pd.Timestamp,
    window_size: int = 60,
) -> Dict[str, pd.DataFrame]:
    """
    For a given date t, construct:
      - window_data: last `window_size` trading days up to t
      - today_cross_section: cross-section at t excluding obvious indices.
    """
    # Filter up to date t
    hist = factor_panel[factor_panel["date"] <= date].copy()
    unique_dates = sorted(hist["date"].unique())

    if len(unique_dates) < window_size:
        raise ValueError(f"Not enough history before {date} to form a {window_size}-day window.")

    last_dates = unique_dates[-window_size:]
    window_data = hist[hist["date"].isin(last_dates)].copy()

    # Today cross-section
    today_cs = factor_panel[factor_panel["date"] == date].copy()
    index_codes = {"000300.SH", "000688.SH", "000985.CSI"}
    today_cs = today_cs[~today_cs["stock_id"].isin(index_codes)]

    return {"window_data": window_data, "today_cross_section": today_cs}


def run_stage1_on_dates(
    dates: List[pd.Timestamp],
    factor_panel: pd.DataFrame,
    index_panel: pd.DataFrame,
) -> pd.DataFrame:
    """
    Run the Stage-1 app on a list of dates and collect evaluation metrics
    into a DataFrame.
    """
    eval_records: List[Dict[str, Any]] = []

    for dt in dates:
        print(f"\n[Multi-window] Running Stage-1 for date: {dt.date()}")

        # Build rolling window and today's cross-section for this date
        window = build_window_for_date(factor_panel, dt, window_size=60)
        window_data = window["window_data"]
        today_cs = window["today_cross_section"]

        # Initial state for the graph
        init_state: Stage1State = {
            "date": dt,
            "window_data": window_data,
            "today_cross_section": today_cs,
            "index_panel": index_panel,
        }

        final_state = app.invoke(init_state)

        evaluation = final_state.get("evaluation")
        if evaluation is None:
            print("  [Warning] No evaluation in final_state for this date.")
            continue

        # Normalize evaluation to a plain dict and ensure date is a Timestamp
        evaluation = dict(evaluation)
        evaluation["date"] = pd.to_datetime(evaluation.get("date", dt))

        eval_records.append(evaluation)

        # Quick one-line summary
        ic_p = evaluation.get("ic_pearson")
        ic_s = evaluation.get("ic_spearman")
        port_ret = evaluation.get("portfolio_ret_1_5")
        spread = evaluation.get("q_spread_Q5_Q1")

        print(
            f"  ic_pearson={ic_p:.4f}  ic_spearman={ic_s:.4f}  "
            f"portfolio_ret_1_5={port_ret:.4f}  q5_minus_q1={spread:.4f}"
        )

    if not eval_records:
        print("\n[Multi-window] No evaluation records collected.")
        return pd.DataFrame()

    eval_df = pd.DataFrame(eval_records).sort_values("date").reset_index(drop=True)
    return eval_df


def main():
    panels = load_panels()
    factor_panel = panels["factor_panel"]
    index_panel = panels["index_panel"]

    dates = pick_late_dates(factor_panel, n_windows=20, skip_first_trading_days=120)

    print("[Multi-window] Selected dates:")
    for d in dates:
        print(" ", d.date())

    eval_df = run_stage1_on_dates(dates, factor_panel, index_panel)

    if not eval_df.empty:
        print("\n[Multi-window] Evaluation summary:")
        cols = ["date", "ic_spearman", "portfolio_ret_1_5", "q_spread_Q5_Q1"]
        existing = [c for c in cols if c in eval_df.columns]
        print(eval_df[existing])
    else:
        print("\n[Multi-window] eval_df is empty.")


if __name__ == "__main__":
    main()
