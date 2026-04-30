import pandas as pd
import matplotlib.pyplot as plt

# ===== 1. 把你的结果放进 DataFrame =====
# 这里我用你贴出来的数据做示例，你可以直接替换为自己的完整结果
data = [
    {"date": "2025-05-26", "ic_spearman": -0.057548, "portfolio_ret_1_5": 0.004331},
    {"date": "2025-05-27", "ic_spearman": -0.009189, "portfolio_ret_1_5": 0.013472},
    {"date": "2025-05-28", "ic_spearman": -0.154641, "portfolio_ret_1_5": 0.016903},
    {"date": "2025-05-29", "ic_spearman": -0.190905, "portfolio_ret_1_5": -0.000353},
    {"date": "2025-05-30", "ic_spearman": -0.174276, "portfolio_ret_1_5": 0.015562},
    {"date": "2025-06-03", "ic_spearman": -0.127309, "portfolio_ret_1_5": 0.004348},
    {"date": "2025-06-04", "ic_spearman": -0.006704, "portfolio_ret_1_5": 0.004469},
    {"date": "2025-06-05", "ic_spearman":  0.023230, "portfolio_ret_1_5": 0.005985},
    {"date": "2025-06-06", "ic_spearman": -0.014885, "portfolio_ret_1_5": -0.002765},
    {"date": "2025-06-09", "ic_spearman":  0.085162, "portfolio_ret_1_5": -0.015905},
    {"date": "2025-06-10", "ic_spearman":  0.224730, "portfolio_ret_1_5": -0.004039},
    {"date": "2025-06-11", "ic_spearman": -0.002883, "portfolio_ret_1_5": -0.010468},
    {"date": "2025-06-12", "ic_spearman": -0.014651, "portfolio_ret_1_5": -0.022008},
    {"date": "2025-06-13", "ic_spearman": -0.013197, "portfolio_ret_1_5": -0.014829},
    {"date": "2025-06-16", "ic_spearman":  0.135795, "portfolio_ret_1_5": -0.004471},
    {"date": "2025-06-17", "ic_spearman": -0.062940, "portfolio_ret_1_5": 0.011359},
    {"date": "2025-06-18", "ic_spearman":  0.008814, "portfolio_ret_1_5": 0.018797},
    {"date": "2025-06-19", "ic_spearman": -0.012377, "portfolio_ret_1_5": 0.027631},
    {"date": "2025-06-20", "ic_spearman": -0.166526, "portfolio_ret_1_5": 0.027796},
    {"date": "2025-06-23", "ic_spearman": -0.009259, "portfolio_ret_1_5": 0.038756},
]

df = pd.DataFrame(data)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# ===== 2. 计算 cumulative portfolio return =====
# 假设 portfolio_ret_1_5 是该window的简单收益率
df["cum_portfolio_ret"] = (1 + df["portfolio_ret_1_5"]).cumprod() - 1

# ===== 3. 画图：Daily Rank IC & Cumulative Portfolio Return =====
fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

# (a) Daily Rank IC
axes[0].plot(df["date"], df["ic_spearman"], marker="o")
axes[0].axhline(0, linestyle="--", linewidth=1)
axes[0].set_ylabel("Daily Rank IC")
axes[0].set_title("Daily Spearman Rank IC")

# (b) Cumulative portfolio return
axes[1].plot(df["date"], df["cum_portfolio_ret"], marker="o")
axes[1].axhline(0, linestyle="--", linewidth=1)
axes[1].set_ylabel("Cumulative Return")
axes[1].set_xlabel("Date")
axes[1].set_title("Cumulative Portfolio Return")

plt.tight_layout()
plt.show()
