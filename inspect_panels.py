import pandas as pd

def inspect_parquet(path, name):
    print(f"\n========== {name} ==========")
    df = pd.read_parquet(path)
    print("Shape:", df.shape)
    print("Index names:", df.index.names)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nDtypes:")
    print(df.dtypes.value_counts())

    print("\nMissing rate (top 10):")
    print(df.isna().mean().sort_values(ascending=False).head(10))

    print("\nHead:")
    print(df.head(3))

# inspect_parquet("data/processed/panel.parquet", "panel")
# inspect_parquet("data/processed/index_panel.parquet", "index_panel")
# inspect_parquet("data/processed/factor_panel.parquet", "factor_panel")
inspect_parquet("data/processed/signals.parquet", "signals")
# inspect_parquet("data/processed/fundamental_raw_panel.parquet", "fundamental_raw_panel")
# inspect_parquet("data/processed/fundamental_features.parquet", "fundamental_features")
# inspect_parquet("data/processed/factor_panel_with_fundamentals.parquet", "factor_panel_with_fundamentals")
inspect_parquet("data/processed/signals_fund.parquet", "signals_fund")

# price_panel = pd.read_parquet("data/processed/panel.parquet")
# fundamental_panel = pd.read_parquet("data/processed/fundamental_raw_panel.parquet")
# print(price_panel.groupby("stock_id")["date"].agg(["min","max"]).head())
# print(fundamental_panel.groupby("stock_id")["date"].agg(["min","max"]).head())

# import pandas as pd

# PATH = "data/processed/factor_panel_with_fundamentals.parquet"
# df = pd.read_parquet(PATH)

# cols = ["profit_to_mktcap", "cfo_to_mktcap", "FCF_yield"]

# summary = (
#     df[cols]
#     .quantile([0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999])
#     .T
# )

# print(summary)
