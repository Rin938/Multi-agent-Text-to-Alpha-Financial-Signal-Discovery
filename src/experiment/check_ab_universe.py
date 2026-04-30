# src/experiments/check_ab_universe.py
import pandas as pd
from pathlib import Path

BASE_PATH = Path("data/processed/signals.parquet")
FUND_PATH = Path("data/processed/signals_fund.parquet")

DATE_COL = "date"
ID_COL = "stock_id"
FWD_COL = "fwd_ret_1_5"

def _load(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if DATE_COL not in df.columns or ID_COL not in df.columns:
        raise ValueError(f"{path} must contain {DATE_COL}, {ID_COL}")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    return df

def main():
    df_base = _load(BASE_PATH)
    df_fund = _load(FUND_PATH)

    dates = sorted(set(df_base[DATE_COL].unique()) & set(df_fund[DATE_COL].unique()))
    if not dates:
        raise ValueError("No overlapping dates between base and fund datasets.")

    bad_days = 0
    for d in dates:
        b = df_base.loc[df_base[DATE_COL] == d, ID_COL].dropna().unique().tolist()
        f = df_fund.loc[df_fund[DATE_COL] == d, ID_COL].dropna().unique().tolist()
        set_b, set_f = set(b), set(f)

        if set_b != set_f:
            bad_days += 1
            only_b = sorted(list(set_b - set_f))[:10]
            only_f = sorted(list(set_f - set_b))[:10]
            print(f"[Mismatch] {d.date()} base={len(set_b)} fund={len(set_f)}")
            print(f"  only_in_base (top10): {only_b}")
            print(f"  only_in_fund (top10): {only_f}")

        # 可选：forward return 覆盖率也对齐（避免“其实是 label 缺失差异”）
        if FWD_COL in df_base.columns and FWD_COL in df_fund.columns:
            cov_b = df_base.loc[df_base[DATE_COL] == d, FWD_COL].notna().mean()
            cov_f = df_fund.loc[df_fund[DATE_COL] == d, FWD_COL].notna().mean()
            if abs(cov_b - cov_f) > 1e-9:
                print(f"[Warn] {d.date()} fwd coverage differs: base={cov_b:.3%} fund={cov_f:.3%}")

    if bad_days > 0:
        raise AssertionError(f"Universe mismatch on {bad_days} days. Fix before A/B.")
    print(f"[OK] Universe matched on {len(dates)} overlapping days.")

if __name__ == "__main__":
    main()
