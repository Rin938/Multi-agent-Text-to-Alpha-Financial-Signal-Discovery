# src/experiment/plot_ab_20d_results.py

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


CSV_PATH = "data/processed/ab_20d/stage1_ab_20d_clean.csv"
OUT_DIR = Path(".")

def _prep_long_df(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["variant", "date"]).reset_index(drop=True)

    assert set(df["variant"].unique()) >= {"base", "fund"}
    return df

def _make_wide(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot(
        index="date",
        columns="variant",
        values=["ic_spearman", "q_spread_Q5_Q1", "portfolio_ret_1_5"]
    ).sort_index()

def _cumulate_returns(r: pd.Series) -> pd.Series:
    return (1.0 + r.fillna(0.0)).cumprod() - 1.0

def plot_rankic(df: pd.DataFrame):
    plt.figure()
    for v in ["base", "fund"]:
        sub = df[df["variant"] == v]
        plt.plot(sub["date"], sub["ic_spearman"], label=v)
    plt.axhline(0, ls="--")
    plt.title("RankIC (Spearman) — Base vs Fund")
    plt.ylabel("RankIC")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "rankic_timeseries.png", dpi=150)
    plt.close()

def plot_qspread(df: pd.DataFrame):
    plt.figure()
    for v in ["base", "fund"]:
        sub = df[df["variant"] == v]
        plt.plot(sub["date"], sub["q_spread_Q5_Q1"], label=v)
    plt.axhline(0, ls="--")
    plt.title("Q5–Q1 Spread — Base vs Fund")
    plt.ylabel("Q5–Q1")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "qspread_timeseries.png", dpi=150)
    plt.close()

def plot_cum_return(df: pd.DataFrame):
    plt.figure()
    for v in ["base", "fund"]:
        sub = df[df["variant"] == v]
        cum = _cumulate_returns(sub["portfolio_ret_1_5"])
        plt.plot(sub["date"], cum, label=v)
    plt.axhline(0, ls="--")
    plt.title("Cumulative Portfolio Return (1–5d)")
    plt.ylabel("Cumulative return")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "portfolio_cum_return.png", dpi=150)
    plt.close()

def plot_deltas(wide: pd.DataFrame):
    # Δ RankIC
    delta_rankic = wide["ic_spearman"]["fund"] - wide["ic_spearman"]["base"]
    plt.figure()
    plt.plot(delta_rankic.index, delta_rankic.values)
    plt.axhline(0, ls="--")
    plt.title("Δ RankIC (Fund − Base)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "delta_rankic.png", dpi=150)
    plt.close()

    # Δ Q-spread
    delta_q = wide["q_spread_Q5_Q1"]["fund"] - wide["q_spread_Q5_Q1"]["base"]
    plt.figure()
    plt.plot(delta_q.index, delta_q.values)
    plt.axhline(0, ls="--")
    plt.title("Δ Q5–Q1 Spread (Fund − Base)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "delta_qspread.png", dpi=150)
    plt.close()

    # Δ cumulative return
    base_cum = _cumulate_returns(wide["portfolio_ret_1_5"]["base"])
    fund_cum = _cumulate_returns(wide["portfolio_ret_1_5"]["fund"])
    delta_cum = fund_cum - base_cum

    plt.figure()
    plt.plot(delta_cum.index, delta_cum.values)
    plt.axhline(0, ls="--")
    plt.title("Δ Cumulative Return (Fund − Base)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "delta_cum_return.png", dpi=150)
    plt.close()

def main():
    df = _prep_long_df(CSV_PATH)
    wide = _make_wide(df)

    plot_rankic(df)
    plot_qspread(df)
    plot_cum_return(df)
    plot_deltas(wide)

if __name__ == "__main__":
    main()