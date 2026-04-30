# from __future__ import annotations

# import ast
# from pathlib import Path
# from typing import List, Set

# import pandas as pd


# DEFAULT_RANDOM_STATE = 42


# def _ensure_list(x):
#     """
#     Normalize announcement_ids field into a Python list.
#     Handles list, numpy array, stringified list, scalar, or NaN.
#     """

#     # already list-like
#     if isinstance(x, (list, tuple, set)):
#         return list(x)

#     # numpy array
#     if hasattr(x, "tolist"):
#         try:
#             return list(x.tolist())
#         except Exception:
#             pass

#     # None / NaN
#     if x is None:
#         return []

#     if isinstance(x, float) and pd.isna(x):
#         return []

#     # string case
#     if isinstance(x, str):
#         x = x.strip()
#         if not x:
#             return []
#         try:
#             parsed = ast.literal_eval(x)
#             if isinstance(parsed, list):
#                 return parsed
#         except Exception:
#             return [x]

#     # fallback
#     return [x]


# def sample_bucket(
#     df: pd.DataFrame,
#     n: int,
#     random_state: int = DEFAULT_RANDOM_STATE,
# ) -> pd.DataFrame:
#     if len(df) <= n:
#         return df.copy()
#     return df.sample(n=n, random_state=random_state)


# def build_stock_day_subset(
#     registry_df: pd.DataFrame,
#     random_state: int = DEFAULT_RANDOM_STATE,
# ) -> pd.DataFrame:
#     # -------- bucket A: single-doc days --------
#     bucket_a = registry_df[registry_df["n_docs_total"] == 1]
#     bucket_a = sample_bucket(bucket_a, 20, random_state=random_state)
#     bucket_a = bucket_a.assign(subset_bucket="single_doc_day")

#     # -------- bucket B: medium multi-doc days --------
#     bucket_b = registry_df[
#         (registry_df["n_docs_total"] >= 2) & (registry_df["n_docs_total"] <= 4)
#     ]
#     bucket_b = sample_bucket(bucket_b, 20, random_state=random_state + 1)
#     bucket_b = bucket_b.assign(subset_bucket="medium_multi_doc_day")

#     # -------- bucket C: complex multi-doc days --------
#     bucket_c = registry_df[
#         (registry_df["n_docs_total"] >= 5) & (registry_df["n_docs_total"] <= 10)
#     ]
#     bucket_c = sample_bucket(bucket_c, 10, random_state=random_state + 2)
#     bucket_c = bucket_c.assign(subset_bucket="complex_multi_doc_day")

#     # -------- bucket D: extreme disclosure packs --------
#     bucket_d = registry_df[registry_df["n_docs_total"] > 10]
#     bucket_d = sample_bucket(bucket_d, 5, random_state=random_state + 3)
#     bucket_d = bucket_d.assign(subset_bucket="extreme_disclosure_pack")

#     # force include known extreme case if present
#     forced_extreme = registry_df[
#         (registry_df["stock_id"] == "688690.SH") &
#         (registry_df["date"].astype(str).str.startswith("2022-06-30"))
#     ]
#     if len(forced_extreme) > 0:
#         forced_extreme = forced_extreme.assign(subset_bucket="forced_extreme_case")
#         bucket_d = pd.concat([bucket_d, forced_extreme], ignore_index=True)

#     # -------- bucket E: has_low_text_doc --------
#     bucket_e = registry_df[registry_df["has_low_text_doc"] == 1]
#     bucket_e = sample_bucket(bucket_e, 5, random_state=random_state + 4)
#     bucket_e = bucket_e.assign(subset_bucket="has_low_text_doc")

#     subset_df = pd.concat(
#         [bucket_a, bucket_b, bucket_c, bucket_d, bucket_e],
#         ignore_index=True,
#     )

#     subset_df = subset_df.drop_duplicates(subset=["date", "stock_id"]).reset_index(drop=True)

#     return subset_df


# def extract_announcement_ids(stock_day_subset_df: pd.DataFrame) -> List[str]:
#     announcement_ids: Set[str] = set()

#     for ids in stock_day_subset_df["announcement_ids"]:
#         for x in _ensure_list(ids):
#             announcement_ids.add(str(x))

#     return sorted(announcement_ids)


# def build_document_master_subset(
#     document_master_df: pd.DataFrame,
#     announcement_ids: List[str],
# ) -> pd.DataFrame:
#     out = document_master_df[
#         document_master_df["announcement_id"].astype(str).isin(set(map(str, announcement_ids)))
#     ].copy()

#     out = out.drop_duplicates(subset=["announcement_id"]).reset_index(drop=True)
#     return out


# def main():
#     registry_path = Path("data/stage2/stock_day_doc_registry.parquet")
#     document_master_path = Path("data/stage2/document_master.parquet")

#     subset_registry_out = Path("data/stage2/stock_day_doc_registry_subset.parquet")
#     subset_document_master_out = Path("data/stage2/document_master_subset.parquet")
#     subset_manifest_out = Path("data/stage2/stock_day_subset_manifest.csv")

#     registry_df = pd.read_parquet(registry_path)
#     document_master_df = pd.read_parquet(document_master_path)

#     stock_day_subset_df = build_stock_day_subset(registry_df)
#     announcement_ids = extract_announcement_ids(stock_day_subset_df)
#     document_master_subset_df = build_document_master_subset(document_master_df, announcement_ids)

#     stock_day_subset_df.to_parquet(subset_registry_out, index=False)
#     document_master_subset_df.to_parquet(subset_document_master_out, index=False)

#     manifest_cols = [
#         "date",
#         "stock_id",
#         "n_docs_total",
#         "n_report_docs",
#         "n_event_docs",
#         "n_governance_docs",
#         "has_low_text_doc",
#         "subset_bucket",
#     ]
#     manifest_df = stock_day_subset_df[manifest_cols].copy()
#     manifest_df.to_csv(subset_manifest_out, index=False, encoding="utf-8-sig")

#     print("subset stock-day rows:", len(stock_day_subset_df))
#     print("subset documents:", len(document_master_subset_df))
#     print("saved:", subset_registry_out)
#     print("saved:", subset_document_master_out)
#     print("saved:", subset_manifest_out)


# if __name__ == "__main__":
#     main()

import pandas as pd

df = pd.read_parquet("data/stage2/document_master_subset.parquet")

print("documents:", len(df))
print("stocks:", df["stock_id"].nunique())
print("effective_dates:", df["effective_date"].nunique())

print("\ndoc_group counts:")
print(df["doc_group"].value_counts(dropna=False))

print("\ndoc_type top10:")
print(df["doc_type"].value_counts(dropna=False).head(10))

reg = pd.read_parquet("data/stage2/stock_day_doc_registry_subset.parquet")
print("stock-day rows:", len(reg))
print("stocks:", reg["stock_id"].nunique())
print("dates:", reg["date"].nunique())