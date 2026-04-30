# src/graphs/stage1_graph.py

from typing import TypedDict, Dict, Any

from datetime import timedelta

import pandas as pd
import json
import numpy as np
import os
from langgraph.graph import StateGraph, END

from src.nodes.summary_node import summary_node
from src.nodes.ranking_node import ranking_node
from src.agents.analyst_agent import run_analyst
from src.agents.strategist_agent import run_strategist
from src.agents.trading_agent import run_trading_agent
from src.experiment.portfolio_execution import build_portfolio_from_spec
from src.agents.risk_team_agent import run_risk_team
from src.nodes.evaluation_node import evaluation_node

DATE_OVERRIDE = os.environ.get("STAGE1_DATE")  # "YYYY-MM-DD"
SIGNALS_PATH_OVERRIDE = os.environ.get("STAGE1_SIGNALS_PATH")  # ".../signals.parquet"

class Stage1State(TypedDict, total=False):
    """
    Shared state passed between nodes in the Stage-1 graph.
    """
    date: pd.Timestamp
    window_data: pd.DataFrame
    today_cross_section: pd.DataFrame
    index_panel: pd.DataFrame

    summary: Dict[str, Any]
    analyst_report: Dict[str, Any]
    strategy_spec: Dict[str, Any]
    ranking: pd.DataFrame
    trade_spec: Dict[str, Any]
    portfolio_pre: pd.DataFrame      
    risk_summary_pre: Dict[str, Any]
    risk_report: Dict[str, Any] 
    portfolio: pd.DataFrame
    risk_summary: Dict[str, Any]
    evaluation: Dict[str, Any]



def summary_node_wrapper(state: Stage1State) -> Stage1State:
    """
    Wrap the pure function `summary_node` so it fits the StateGraph signature.
    """
    update = summary_node(state)
    new_state: Stage1State = {**state, **update}
    return new_state


def analyst_node(state: Stage1State) -> Stage1State:
    """
    Call the AnalystAgent with `summary` and attach its output to the state.
    """
    summary = state.get("summary")
    if summary is None:
        raise ValueError("Analyst node requires `summary` in state.")
    analyst_report = run_analyst(summary)
    new_state: Stage1State = {**state, "analyst_report": analyst_report}
    return new_state


def strategist_node(state: Stage1State) -> Stage1State:
    """
    Call the StrategistAgent with `summary` and `analyst_report`,
    and attach the resulting `strategy_spec` to the state.
    """
    summary = state.get("summary")
    analyst_report = state.get("analyst_report")
    if summary is None or analyst_report is None:
        raise ValueError("Strategist node requires `summary` and `analyst_report` in state.")
    strategy_spec = run_strategist(summary, analyst_report)
    new_state: Stage1State = {**state, "strategy_spec": strategy_spec}
    return new_state


def ranking_node_wrapper(state: Stage1State) -> Stage1State:
    """
    Wrap the pure function `ranking_node` so it fits the StateGraph signature.
    """
    update = ranking_node(state)
    new_state: Stage1State = {**state, **update}
    return new_state

def trading_node(state: Stage1State) -> Stage1State:
    ranking = state.get("ranking")
    analyst_report = state.get("analyst_report")
    strategy_spec = state.get("strategy_spec")

    if ranking is None or analyst_report is None or strategy_spec is None:
        raise ValueError("Trading node requires ranking, analyst_report, strategy_spec in state.")

    trade_spec = run_trading_agent(ranking, analyst_report, strategy_spec)
    new_state: Stage1State = {**state, "trade_spec": trade_spec}
    return new_state

def execution_pre_node(state: Stage1State) -> Stage1State:
    """
    First-pass execution:
    - Uses the TradingAgent's trade_spec directly.
    - Produces a preliminary portfolio and risk summary (before risk team adjustments).
    """
    ranking = state.get("ranking")
    trade_spec = state.get("trade_spec")

    if ranking is None or trade_spec is None:
        raise ValueError("execution_pre_node requires ranking and trade_spec.")

    portfolio_df, risk_summary = build_portfolio_from_spec(ranking, trade_spec)

    new_state: Stage1State = {
        **state,
        "portfolio_pre": portfolio_df,
        "risk_summary_pre": risk_summary,
    }
    return new_state

def risk_team_node(state: Stage1State) -> Stage1State:
    """
    RiskTeam node:
      - Takes analyst_report, strategy_spec, trade_spec, risk_summary
      - Runs two LLM risk officers + a manager
      - Produces a risk_report including an "effective_trade_spec" suggestion.

    For now, we do NOT automatically change the portfolio.
    Later, we could wire effective_trade_spec into a second execution pass.
    """
    analyst_report = state.get("analyst_report")
    strategy_spec = state.get("strategy_spec")
    trade_spec = state.get("trade_spec")
    risk_summary_pre = state.get("risk_summary_pre")

    if analyst_report is None or strategy_spec is None or trade_spec is None:
        raise ValueError("RiskTeam node requires analyst_report, strategy_spec and trade_spec.")
    if risk_summary_pre is None:
        raise ValueError("RiskTeam node requires risk_summary_pre from execution_pre_node.")

    risk_report = run_risk_team(
        analyst_report=analyst_report,
        strategy_spec=strategy_spec,
        trade_spec=trade_spec,
        risk_summary=risk_summary_pre,
    )

    new_state: Stage1State = {
        **state,
        "risk_report": risk_report,
    }
    return new_state

def execution_final_node(state: Stage1State) -> Stage1State:
    """
    Second-pass execution:
    - Takes the ranking and the RiskTeam's effective_trade_spec.
    - Builds the final portfolio and final risk summary.
    This portfolio is what we will use for backtesting.
    """
    ranking = state.get("ranking")
    trade_spec_original = state.get("trade_spec")
    risk_report = state.get("risk_report")

    if ranking is None or trade_spec_original is None:
        raise ValueError("execution_final_node requires ranking and trade_spec.")

    # Default: use original trade_spec; override if risk_report provides an effective one.
    trade_spec_eff = dict(trade_spec_original)
    if isinstance(risk_report, dict):
        eff = risk_report.get("effective_trade_spec")
        if isinstance(eff, dict):
            trade_spec_eff.update(eff)

    portfolio_df, risk_summary = build_portfolio_from_spec(ranking, trade_spec_eff)

    new_state: Stage1State = {
        **state,
        "portfolio": portfolio_df,
        "risk_summary": risk_summary,
    }
    return new_state


def build_stage1_graph() -> StateGraph:
    graph = StateGraph(Stage1State)

    # Register nodes
    graph.add_node("summary", summary_node_wrapper)
    graph.add_node("analyst", analyst_node)
    graph.add_node("strategist", strategist_node)
    graph.add_node("ranking", ranking_node_wrapper)
    graph.add_node("trading", trading_node)
    graph.add_node("execution_pre", execution_pre_node)
    graph.add_node("risk_team", risk_team_node)
    graph.add_node("execution_final", execution_final_node)
    graph.add_node("evaluation", evaluation_node)

    # Define edges
    graph.set_entry_point("summary")
    graph.add_edge("summary", "analyst")
    graph.add_edge("analyst", "strategist")
    graph.add_edge("strategist", "ranking")
    graph.add_edge("ranking", "trading")
    graph.add_edge("trading", "execution_pre")
    graph.add_edge("execution_pre", "risk_team")
    graph.add_edge("risk_team", "execution_final")
    graph.add_edge("execution_final", "evaluation")
    graph.add_edge("evaluation", END)

    return graph

# Build a global Stage-1 app that can be imported by other modules
_graph = build_stage1_graph()
app = _graph.compile()

# --------- Simple demo runner --------- #

def _load_signal(path: str = "data/processed/signals_fund.parquet") -> pd.DataFrame:
    """
    Load signal from parquet.
    """
    actual_path = SIGNALS_PATH_OVERRIDE or path
    df = pd.read_parquet(actual_path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def _load_index_panel(path: str = "data/processed/index_panel.parquet") -> pd.DataFrame:
    """
    Load index_panel from parquet.
    """
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def demo_run():
    """
    Convenience function to run the Stage-1 graph on a single date
    to verify that SummaryNode + AnalystAgent + StrategistAgent + RankingNode
    work end-to-end.
    """
    factor_panel = _load_signal()
    index_panel = _load_index_panel()

    factor_panel = factor_panel.sort_values("date")
    all_dates = factor_panel["date"].unique()
    if len(all_dates) < 61:
        raise ValueError("Not enough history to form a 60-day window.")

    # Choose date t:
    # 1) If STAGE1_DATE is provided, use that date (must exist in data)
    # 2) Otherwise, keep your original choice: all_dates[60]
    if DATE_OVERRIDE:
        t_req = pd.to_datetime(DATE_OVERRIDE).normalize()
        all_dates_norm = pd.to_datetime(all_dates).astype("datetime64[ns]")
        # normalize unique dates
        all_dates_norm = pd.to_datetime(all_dates_norm).normalize()

        if t_req not in set(all_dates_norm):
            raise ValueError(
                f"STAGE1_DATE={DATE_OVERRIDE} not found in signals. "
                f"Available range: {all_dates_norm.min()} -> {all_dates_norm.max()}"
            )
        t = t_req
    else:
        t = pd.to_datetime(all_dates[60]).normalize()

    # Build window_data: last 60 trading days ending at t (inclusive)
    fp_dates = pd.to_datetime(factor_panel["date"]).dt.normalize()
    factor_panel = factor_panel.assign(date=fp_dates)

    window_df = factor_panel[factor_panel["date"] <= t].copy()
    unique_dates = sorted(window_df["date"].unique())
    if len(unique_dates) < 60:
        raise ValueError(
            f"Not enough history before {t} to form a 60-day window. "
            f"Only {len(unique_dates)} days available."
        )
    last_60_dates = unique_dates[-70:-10]
    window_df = window_df[window_df["date"].isin(last_60_dates)]

    # Today cross-section at t (exclude obvious indices)
    today_df = factor_panel[factor_panel["date"] == t].copy()
    index_codes = {"000300.SH", "000688.SH", "000985.CSI"}
    today_df = today_df[~today_df["stock_id"].isin(index_codes)]

    # Initial state
    init_state: Stage1State = {
        "date": t,
        "window_data": window_df,
        "today_cross_section": today_df,
        "index_panel": index_panel,
    }

    final_state = app.invoke(init_state)

    print("\n[Stage-1 Demo] Final state keys:", list(final_state.keys()))
    print("\n[Stage-1 Demo] Date:", final_state["date"])
    print("\n[Stage-1 Demo] Summary meta:")
    print(final_state["summary"]["meta"])

    print("\n[Stage-1 Demo] Analyst report (truncated):")
    from pprint import pprint
    pprint(final_state["analyst_report"])

    print("\n[Stage-1 Demo] Strategy spec:")
    pprint(final_state["strategy_spec"])

    print("\n[Stage-1 Demo] Top-5 ranking:")
    ranking = final_state["ranking"]
    pprint(ranking.head(5))

    print("\n[Stage-1 Demo] Trade spec (original):")
    pprint(final_state["trade_spec"])

    print("\n[Stage-1 Demo] Pre-risk portfolio (head):")
    print(final_state["portfolio_pre"].head())
    print("\n[Stage-1 Demo] Pre-risk summary:")
    pprint(final_state["risk_summary_pre"])

    print("\n[Stage-1 Demo] Risk report effective_trade_spec:")
    pprint(final_state["risk_report"]["effective_trade_spec"])

    print("\n[Stage-1 Demo] Final portfolio (head):")
    print(final_state["portfolio"].head())
    print("\n[Stage-1 Demo] Final risk summary:")
    pprint(final_state["risk_summary"])

    print("\n[Stage-1 Demo] Evaluation:")
    pprint(final_state.get("evaluation"))

    if "ranking_diagnostics" in final_state:
        print("[Stage-1 Demo] ranking_diagnostics:")
        print(final_state["ranking_diagnostics"])


if __name__ == "__main__":
    demo_run()
