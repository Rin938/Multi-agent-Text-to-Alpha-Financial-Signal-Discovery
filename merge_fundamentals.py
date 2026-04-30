import os
import numpy as np
import pandas as pd

FACTOR_PANEL_PATH = "data/processed/factor_panel.parquet"
FUND_FEAT_PATH = "data/processed/fundamental_features.parquet"
OUT_PATH = "data/processed/factor_panel_with_fundamentals.parquet"

def main():
    fp = pd.read_parquet(FACTOR_PANEL_PATH)
    ff = pd.read_parquet(FUND_FEAT_PATH)

    # 1) 强校验：避免 many-to-one / many-to-many
    dup_fp = fp.duplicated(["date", "stock_id"]).sum()
    dup_ff = ff.duplicated(["date", "stock_id"]).sum()
    if dup_fp:
        raise ValueError(f"factor_panel has {dup_fp} duplicated (date, stock_id)")
    if dup_ff:
        raise ValueError(f"fundamental_features has {dup_ff} duplicated (date, stock_id)")

    # 2) 避免 name 冲突：保留 factor_panel 的 name
    ff2 = ff.drop(columns=["name"], errors="ignore")

    # 3) 左连接：以 factor_panel 为主表
    merged = fp.merge(ff2, on=["date", "stock_id"], how="left")

    # 4) 行数校验：merge 不得放大
    if len(merged) != len(fp):
        raise ValueError(f"Row count changed after merge: {len(fp)} -> {len(merged)}")

    # 5) 新增派生：profit_to_mktcap / cfo_to_mktcap
    #    需要 total_mktcap + 两个原始水平值字段
    needed = ["total_mktcap", "fa_profit_ttm", "fa_operactcashflow_ttm"]
    missing = [c for c in needed if c not in merged.columns]
    if missing:
        print(f"[WARN] Skip derived ratios: missing columns {missing}")
    else:
        mktcap = pd.to_numeric(merged["total_mktcap"], errors="coerce")
        mktcap = mktcap.where(mktcap > 0, np.nan)

        prof = pd.to_numeric(merged["fa_profit_ttm"], errors="coerce")
        cfo = pd.to_numeric(merged["fa_operactcashflow_ttm"], errors="coerce")

        merged["profit_to_mktcap"] = prof / mktcap
        merged["cfo_to_mktcap"] = cfo / mktcap

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    merged.to_parquet(OUT_PATH, index=False)
    print(f"[OK] Saved merged panel -> {OUT_PATH}")
    print(f"[INFO] shape={merged.shape}")

    # 6) 可选：打印新增列的缺失率（快速 sanity）
    new_cols = [c for c in ff2.columns if c not in ["date", "stock_id"]]
    # 把派生列也加进去看一眼
    for extra in ["profit_to_mktcap", "cfo_to_mktcap"]:
        if extra in merged.columns:
            new_cols.append(extra)

    miss = merged[new_cols].isna().mean().sort_values(ascending=False)
    print("\n[INFO] Missing rate of newly merged fundamental features (top 12):")
    print(miss.head(12))

if __name__ == "__main__":
    main()
