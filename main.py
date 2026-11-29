#Step 1 loading in the data
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "forestfires.csv"
PLOTS_DIR = BASE_DIR / "plots"
PLOTS_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42

df = pd.read_csv(DATA_PATH)

print("Shape (rows, columns):", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nColumn types:\n", df.dtypes)
print("\nMissing values per column:\n", df.isna().sum())
print("\nSummary statistics:\n", df.describe().T)

zero_count = (df["area"] == 0).sum()
print(f"\nFires with area = 0: {zero_count} of {len(df)} ({zero_count / len(df):.1%})")

#Step 2 Exploratory Data Analysis (EDA)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Month_Order = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
Day_Order = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

df["log_area"] = np.log1p(df["area"])

# plot 1 target distribution
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

#panel 1: zero area vs non-zero area
nonzero_count = len(df) - zero_count
axes[0].bar(["Zero Area", "Non-Zero Area"], [zero_count, nonzero_count], color=["gray", "firebrick"])
axes[0].set_title("Zero Area vs Non-Zero Area")
axes[0].set_ylabel("Number of Fires")
axes[0].set_ylim(0, max(zero_count, nonzero_count) * 1.15)
for i, v in enumerate([zero_count, nonzero_count]):
    axes[0].text(i, v + 3, f"{v} ({v / len(df):.1%})", ha="center")

#panel 2: raw area histogram
axes[1].hist(df["area"], bins=50, color="firebrick")
axes[1].set_title("burned area (hectares)")
axes[1].set_xlabel("area (ha)")
axes[1].set_ylabel("Number of Fires")

# panel 3: log area histogram
axes[2].hist(df["log_area"], bins=30, color="darkorange")
axes[2].set_title("Burned Area after ln(area + 1)")
axes[2].set_xlabel("ln(area + 1)")
axes[2].set_ylabel("Number of Fires")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "eda_target_distribution.png", dpi=150)
plt.close()
print("Saved eda_target_distribution.png")

# plot 2: fires and burned area by month and day
month_stats = df.groupby("month")["log_area"].agg(["count", "mean"]).reindex(Month_Order, fill_value=0)
day_stats = df.groupby("day")["log_area"].agg(["count", "mean"]).reindex(Day_Order, fill_value=0)

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

axes[0, 0].bar(month_stats.index, month_stats["count"], color="steelblue")
axes[0, 0].set_title("Number of Fires by Month")
axes[0, 1].bar(month_stats.index, month_stats["mean"], color="firebrick")
axes[0, 1].set_title("Mean ln(area + 1) by Month")
axes[1, 0].bar(day_stats.index, day_stats["count"], color="steelblue")
axes[1, 0].set_title("Number of Fires by Day")
axes[1, 1].bar(day_stats.index, day_stats["mean"], color="firebrick")
axes[1, 1].set_title("Mean ln(area + 1) by Day")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "eda_month_day.png", dpi=150)
plt.close()

print("\nFires and mean ln(area + 1) by month:\n", month_stats.round(2))
print("\nFires and mean ln(area + 1) by day:\n", day_stats.round(2))

# plot 3: where fires happen in the park (X, Y grid)
count_grid = df.pivot_table(index="Y", columns="X", values="area", aggfunc="count").reindex(
    index=range(1, 10), columns=range(1, 10))
mean_grid = df.pivot_table(index="Y", columns="X", values="log_area", aggfunc="mean").reindex(
    index=range(1, 10), columns=range(1, 10))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, grid, title, cmap in [
    (axes[0], count_grid, "Number of Fires per Park Cell", "Blues"),
    (axes[1], mean_grid, "Mean ln(area + 1) per Park Cell", "Reds"),
]:
    im = ax.imshow(grid, cmap=cmap, origin="upper")
    ax.set_xticks(range(9))
    ax.set_xticklabels(range(1, 10))
    ax.set_yticks(range(9))
    ax.set_yticklabels(range(1, 10))
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "eda_xy_map.png", dpi=150)
plt.close()
print("Saved eda_xy_map.png")


#step 3 preprocessing 

#seperate features from target 
X = df.drop(columns=["area", "log_area"])
y_log = df["log_area"]
y_raw = df["area"]

#one-hot encode month and day columns
X = pd.get_dummies(X, columns=["month", "day"], dtype=int)

print ("\nFeature matrix shape:", X.shape)
print("Columns:\n", list(X.columns))