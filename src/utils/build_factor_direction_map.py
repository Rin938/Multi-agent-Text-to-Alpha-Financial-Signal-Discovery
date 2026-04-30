# src/utils/build_factor_direction_map.py
from pathlib import Path
import json
import numpy as np
import pandas as pd

def spearman_ic(x: pd.Series, y: pd.Series) -> float:
    df = pd.concat([x, y], axis=1).dropna()
    if len(df) < 10:
        return np.nan
    return df.iloc[:, 0].rank().corr(df.iloc[:, 1].rank())

def build_direction_map(
    panel: pd.DataFrame,
    factor_cols: list[str],
    fwd_col: str = "fwd_ret_1_5",
    min_days: int = 30,
    min_cs: int = 30,
) -> dict[str, int]:
    # panel: long df with ['date','stock_id', factors..., fwd_col]
    out = {}
    ics = {f: [] for f in factor_cols}

    for d, cs in panel.groupby("date"):
        if cs.shape[0] < min_cs:
            continue
        y = cs[fwd_col] if fwd_col in cs.columns else None
        if y is None:
            raise ValueError(f"Missing {fwd_col} in panel.")
        for f in factor_cols:
            if f not in cs.columns:
                continue
            ic = spearman_ic(cs[f], y)
            if np.isfinite(ic):
                ics[f].append(ic)

    for f in factor_cols:
        arr = np.array(ics.get(f, []), dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) < min_days:
            out[f] = 1  # 数据不足：默认不翻
            continue
        ic_center = float(np.nanmedian(arr))  # 用 median 比 mean 稳
        out[f] = 1 if ic_center >= 0 else -1

    return out

if __name__ == "__main__":
    # 你自己把 window_data / factor_panel 的路径换成实际读取方式
    # 关键：需要包含 forward return 列（例如 fwd_ret_1_5）和所有 factor 列
    panel_path = Path("data/processed/signals_fund.parquet")
    df = pd.read_parquet(panel_path)

    factor_cols = [c for c in df.columns if c not in ("date", "stock_id", "name", "fwd_ret_1_5")]
    direction = build_direction_map(df, factor_cols, fwd_col="fwd_ret_1_5")

    out_path = Path("src/configs/factor_direction_map.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(direction, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved to {out_path}")
