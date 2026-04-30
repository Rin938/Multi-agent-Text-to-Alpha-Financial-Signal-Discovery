import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.factors.factor_engine import compute_all_factors


if __name__ == "__main__":
    compute_all_factors(
        panel_path="data/processed/panel.parquet",
        index_panel_path="data/processed/index_panel.parquet",
        factor_universe_path="src/configs/factor_universe_v2.json",
        out_path="data/processed/factor_panel.parquet",
    )

# import pandas as pd

# df = pd.read_parquet("data/processed/factor_panel.parquet")
# print(df.columns)
# print(df[["date", "stock_id", "MOM_60_5", "REV_5", "LowVol_60", "Beta_STAR50_60",
#           "LIQ_Amihud_20", "Value_PB"]].head(10))

# print(df[["MOM_60_5", "REV_5", "LowVol_60", "Beta_STAR50_60",
#           "LIQ_Amihud_20", "Value_PB"]].describe())
