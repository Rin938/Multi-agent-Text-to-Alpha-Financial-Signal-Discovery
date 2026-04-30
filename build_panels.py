import os
import sys

# Make project root importable (so "src" can be imported)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data.loader import (
    build_and_save_panel,
    build_and_save_index_panel,
)

if __name__ == "__main__":
    # 1) Build stock panel
    build_and_save_panel(
        raw_dir="data/raw",
        out_path="data/processed/panel.parquet",
    )

    # 2) Build index panel
    build_and_save_index_panel(
        raw_dir="data/raw",
        out_path="data/processed/index_panel.parquet",
    )
