import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.backtest.baseline import run_baseline_backtest

if __name__ == "__main__":
    run_baseline_backtest(
        signals_path="data/processed/signals.parquet",
        factor_panel_path="data/processed/factor_panel.parquet",
        strategy_config_path="src/configs/strategy_config_v1.json",
        report_path="reports/baseline_report_v1.md",
    )
