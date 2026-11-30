#step 1 loading in the data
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

#----------------------------------------------

#step 2 Exploratory Data Analysis (EDA)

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

#panel 3: log area histogram
axes[2].hist(df["log_area"], bins=30, color="darkorange")
axes[2].set_title("Burned Area after ln(area + 1)")
axes[2].set_xlabel("ln(area + 1)")
axes[2].set_ylabel("Number of Fires")

plt.tight_layout()
plt.savefig(PLOTS_DIR / "eda_target_distribution.png", dpi=150)
plt.close()
print("Saved eda_target_distribution.png")

#plot 2: fires and burned area by month and day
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

#plot 3: where fires happen in the park (X, Y grid)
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

#------------------------------------------------

#step 3 preprocessing 

X = df.drop(columns=["area", "log_area"])
y_log = df["log_area"]
y_raw = df["area"]

#one-hot encode month and day columns
X = pd.get_dummies(X, columns=["month", "day"], dtype=int)

print ("\nFeature matrix shape:", X.shape)
print("Columns:\n", list(X.columns))

from sklearn.model_selection import train_test_split

#grouping the fires by size
size_bins = pd.cut(y_log, bins=[-1, 0, 1, 2, 3, np.inf], labels=False)
print("\n Fires per size bin:\n", size_bins.value_counts().sort_index())

X_train, X_test, y_train_log, y_test_log, y_train_raw, y_test_raw = train_test_split(
    X, y_log, y_raw,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=size_bins
)

print("\nTrain shape:", X_train.shape, " Test shape:", X_test.shape)
print(f"Zero-area share train: {(y_train_raw == 0).mean():.1%}  test: {(y_test_raw == 0).mean():.1%}")
print(f"Largest fire train: {y_train_raw.max():.2f} ha  test: {y_test_raw.max():.2f} ha")

#------------------------------------------------

#step 4 baseline models

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def score(name, y_true_raw, y_pred_raw):
    y_pred_raw = np.clip(y_pred_raw, 0, None)
    y_true_log = np.log1p(y_true_raw)
    y_pred_log = np.log1p(y_pred_raw)
    return {
        "model": name,
        "MAE_ha": mean_absolute_error(y_true_raw, y_pred_raw),
        "RMSE_ha": np.sqrt(mean_squared_error(y_true_raw, y_pred_raw)),
        "R2_ha": r2_score(y_true_raw, y_pred_raw),
        "MAE_log": mean_absolute_error(y_true_log, y_pred_log),
        "RMSE_log": np.sqrt(mean_squared_error(y_true_log, y_pred_log)),
        "R2_log": r2_score(y_true_log, y_pred_log),
    }

mean_pred = np.full(len(y_test_raw), y_train_raw.mean())
median_pred = np.full(len(y_test_raw), y_train_raw.median())

#fair baseline for the log scale: predict the training mean of ln(area + 1)
log_mean_pred = np.full(len(y_test_raw), np.expm1(y_train_log.mean()))

results = [
    score("Baseline: mean", y_test_raw, mean_pred),
    score("Baseline: median", y_test_raw, median_pred),
    score("Baseline: log-mean", y_test_raw, log_mean_pred),
]

print(f"\nTrain mean area: {y_train_raw.mean():.2f} ha   Train median area: {y_train_raw.median():.2f} ha")
results_df = pd.DataFrame(results).set_index("model")
print("\nTest-set scores:\n", results_df.round(3))

#------------------------------------------------

#step 5 cross-validation

from sklearn.model_selection import StratifiedKFold

train_bins = size_bins.loc[X_train.index]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_splits = list(skf.split(X_train, train_bins))

print("\n5-fold CV on the training set:")
for fold, (train_idx, val_idx) in enumerate(cv_splits, start=1):
    val_zero_share = (y_train_raw.iloc[val_idx] == 0).mean()
    print(f"  Fold {fold}: train {len(train_idx)}  validate {len(val_idx)}  zero-area share {val_zero_share:.1%}")

#------------------------------------------------

#step 6 random forest regression
import time
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, cross_val_score

# CV baseline: always predict the training folds mean of ln(area+1)
dummy_scores = cross_val_score(DummyRegressor(strategy="mean"), X_train, y_train_log,
                               cv=cv_splits, scoring="neg_root_mean_squared_error")
cv_baseline_rmse = -dummy_scores.mean()
print(f"\nCV baseline RMSE (log scale): {cv_baseline_rmse:.4f}")

rf_param_grid = {
    "n_estimators": [100, 300, 500],
    "max_depth": [None, 3, 5, 10],
    "min_samples_leaf": [1, 5, 10, 20],
}

rf_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=RANDOM_STATE),
    param_grid=rf_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv_splits,
    return_train_score=True,
    n_jobs=-1,
)

start = time.time()
rf_search.fit(X_train, y_train_log)
print(f"Random Forest grid search took {time.time() - start:.1f} seconds")

print("Best RF parameters:", rf_search.best_params_)
print(f"Best RF CV RMSE (log scale): {-rf_search.best_score_:.4f}")


#rf tuning plots
rf_cv = pd.DataFrame(rf_search.cv_results_)
rf_cv["val_rmse"] = -rf_cv["mean_test_score"]
rf_cv["train_rmse"] = -rf_cv["mean_train_score"]
rf_cv["depth_label"] = rf_cv["param_max_depth"].apply(lambda d: "None" if pd.isna(d) else str(int(d)))

depth_labels = ["3", "5", "10", "None"]
best_rf = rf_search.best_params_

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

#panel 1: max_depth x min_samples_leaf (n_estimators fixed at best)
subset = rf_cv[rf_cv["param_n_estimators"] == best_rf["n_estimators"]]
for leaf in rf_param_grid["min_samples_leaf"]:
    rows = subset[subset["param_min_samples_leaf"] == leaf].set_index("depth_label").reindex(depth_labels)
    line, = axes[0].plot(depth_labels, rows["val_rmse"], marker="o", label=f"leaf={leaf} validation")
    axes[0].plot(depth_labels, rows["train_rmse"], marker="o", linestyle="--", color=line.get_color(), alpha=0.5)
axes[0].plot([], [], linestyle="--", color="gray", label="dashed = train")
axes[0].axhline(cv_baseline_rmse, color="black", linestyle=":", label="CV baseline (mean)")
axes[0].set_title(f"RF: max_depth and min_samples_leaf (n_estimators={best_rf['n_estimators']})")
axes[0].set_xlabel("max_depth")
axes[0].set_ylabel("RMSE (log scale)")
axes[0].legend(fontsize=8)

#panel 2: n_estimators (depth and leaf fixed at best)
best_depth_label = "None" if best_rf["max_depth"] is None else str(best_rf["max_depth"])
subset = rf_cv[(rf_cv["depth_label"] == best_depth_label) &
               (rf_cv["param_min_samples_leaf"] == best_rf["min_samples_leaf"])].sort_values("param_n_estimators")
axes[1].plot(subset["param_n_estimators"], subset["val_rmse"], marker="o", label="validation")
axes[1].plot(subset["param_n_estimators"], subset["train_rmse"], marker="o", linestyle="--", label="train")
axes[1].axhline(cv_baseline_rmse, color="black", linestyle=":", label="CV baseline (mean)")
axes[1].set_title(f"RF: n_estimators (max_depth={best_depth_label}, leaf={best_rf['min_samples_leaf']})")
axes[1].set_xlabel("n_estimators")
axes[1].set_ylabel("RMSE (log scale)")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "rf_tuning.png", dpi=150)
plt.close()
print("Saved rf_tuning.png")

#----------------------------------------------------

#step 7 random forest results
rf_best = rf_search.best_estimator_

rf_train_pred = np.expm1(rf_best.predict(X_train))
rf_test_pred = np.expm1(rf_best.predict(X_test))

rf_train_scores = score("Random Forest (train)", y_train_raw, rf_train_pred)
rf_test_scores = score("Random Forest", y_test_raw, rf_test_pred)
results.append(rf_test_scores)

print("\nRandom Forest train vs test:\n",
      pd.DataFrame([rf_train_scores, rf_test_scores]).set_index("model").round(3))
print(f"RF test predictions range: {rf_test_pred.min():.2f} to {rf_test_pred.max():.2f} ha")

#predicted vs actual (log scale)
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(np.log1p(y_test_raw), np.log1p(np.clip(rf_test_pred, 0, None)), alpha=0.6, color="forestgreen")
lim = [0, np.log1p(y_test_raw).max() * 1.05]
ax.plot(lim, lim, linestyle="--", color="gray", label="perfect prediction")
ax.set_xlabel("Actual ln(area + 1)")
ax.set_ylabel("Predicted ln(area + 1)")
ax.set_title("Random Forest: predicted vs actual (test set)")
ax.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "rf_pred_vs_actual.png", dpi=150)
plt.close()
print("Saved rf_pred_vs_actual.png")

#----------------------------------------------------

#step 8 gradient boosting tuning
from sklearn.ensemble import GradientBoostingRegressor

gb_param_grid = {
    "n_estimators": [50, 100, 200, 300, 500],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [1, 2, 3, 5],
}

gb_search = GridSearchCV(
    estimator=GradientBoostingRegressor(random_state=RANDOM_STATE),
    param_grid=gb_param_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv_splits,
    return_train_score=True,
    n_jobs=-1,
)

start = time.time()
gb_search.fit(X_train, y_train_log)
print(f"\nGradient Boosting grid search took {time.time() - start:.1f} seconds")

print("Best GB parameters:", gb_search.best_params_)
print(f"Best GB CV RMSE (log scale): {-gb_search.best_score_:.4f}")
print(f"CV baseline RMSE (log scale): {cv_baseline_rmse:.4f}")

#gb tuning plots
gb_cv = pd.DataFrame(gb_search.cv_results_)
gb_cv["val_rmse"] = -gb_cv["mean_test_score"]
gb_cv["train_rmse"] = -gb_cv["mean_train_score"]
best_gb = gb_search.best_params_

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

#panel 1: n_estimators x learning_rate (max_depth fixed at best)
subset = gb_cv[gb_cv["param_max_depth"] == best_gb["max_depth"]]
for lr in gb_param_grid["learning_rate"]:
    rows = subset[subset["param_learning_rate"] == lr].sort_values("param_n_estimators")
    line, = axes[0].plot(rows["param_n_estimators"], rows["val_rmse"], marker="o", label=f"lr={lr} validation")
    axes[0].plot(rows["param_n_estimators"], rows["train_rmse"], marker="o", linestyle="--", color=line.get_color(), alpha=0.5)
axes[0].plot([], [], linestyle="--", color="gray", label="dashed = train")
axes[0].axhline(cv_baseline_rmse, color="black", linestyle=":", label="CV baseline (mean)")
axes[0].set_title(f"GB: n_estimators and learning_rate (max_depth={best_gb['max_depth']})")
axes[0].set_xlabel("n_estimators")
axes[0].set_ylabel("RMSE (log scale)")
axes[0].legend(fontsize=8)

#panel 2: max_depth x learning_rate (n_estimators fixed at best)
subset = gb_cv[gb_cv["param_n_estimators"] == best_gb["n_estimators"]]
for lr in gb_param_grid["learning_rate"]:
    rows = subset[subset["param_learning_rate"] == lr].sort_values("param_max_depth")
    line, = axes[1].plot(rows["param_max_depth"], rows["val_rmse"], marker="o", label=f"lr={lr} validation")
    axes[1].plot(rows["param_max_depth"], rows["train_rmse"], marker="o", linestyle="--", color=line.get_color(), alpha=0.5)
axes[1].plot([], [], linestyle="--", color="gray", label="dashed = train")
axes[1].axhline(cv_baseline_rmse, color="black", linestyle=":", label="CV baseline (mean)")
axes[1].set_title(f"GB: max_depth and learning_rate (n_estimators={best_gb['n_estimators']})")
axes[1].set_xlabel("max_depth")
axes[1].set_xticks(gb_param_grid["max_depth"])
axes[1].set_ylabel("RMSE (log scale)")
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(PLOTS_DIR / "gb_tuning.png", dpi=150)
plt.close()
print("Saved gb_tuning.png")

#----------------------------------------------------

#step 9 gradient boosting results
gb_best = gb_search.best_estimator_

gb_train_pred = np.expm1(gb_best.predict(X_train))
gb_test_pred = np.expm1(gb_best.predict(X_test))

gb_train_scores = score("Gradient Boosting (train)", y_train_raw, gb_train_pred)
gb_test_scores = score("Gradient Boosting", y_test_raw, gb_test_pred)
results.append(gb_test_scores)

print("\nGradient Boosting train vs test:\n",
      pd.DataFrame([gb_train_scores, gb_test_scores]).set_index("model").round(3))
print(f"GB test predictions range: {gb_test_pred.min():.2f} to {gb_test_pred.max():.2f} ha")

#predicted vs actual (log scale)
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(np.log1p(y_test_raw), np.log1p(np.clip(gb_test_pred, 0, None)), alpha=0.6, color="steelblue")
lim = [0, np.log1p(y_test_raw).max() * 1.05]
ax.plot(lim, lim, linestyle="--", color="gray", label="perfect prediction")
ax.set_xlabel("Actual ln(area + 1)")
ax.set_ylabel("Predicted ln(area + 1)")
ax.set_title("Gradient Boosting: predicted vs actual (test set)")
ax.legend()
plt.tight_layout()
plt.savefig(PLOTS_DIR / "gb_pred_vs_actual.png", dpi=150)
plt.close()
print("Saved gb_pred_vs_actual.png")

#----------------------------------------------------

#step 10 model comparison
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

comparison = pd.DataFrame(results).set_index("model")
print("\nFinal comparison (test set, lower is better except R2):\n", comparison.round(3))
comparison.round(4).to_csv(RESULTS_DIR / "model_comparison.csv")
print("Saved results/model_comparison.csv")

#train vs test scores for both models
train_vs_test = pd.DataFrame([rf_train_scores, rf_test_scores, gb_train_scores, gb_test_scores]).set_index("model")
print("\nTrain vs test (both models):\n", train_vs_test.round(3))
train_vs_test.round(4).to_csv(RESULTS_DIR / "train_vs_test.csv")
print("Saved results/train_vs_test.csv")

#bar chart: three metrics, one panel each
metrics = [("MAE_ha", "MAE (hectares)"), ("RMSE_ha", "RMSE (hectares)"), ("RMSE_log", "RMSE (log scale)")]
colors = ["gray", "silver","darkgray", "forestgreen", "steelblue"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, (col, title) in zip(axes, metrics):
    bars = ax.bar(range(len(comparison)), comparison[col], color=colors)
    ax.set_xticks(range(len(comparison)))
    ax.set_xticklabels([m.replace("Baseline: ", "Base: ").replace(" ", "\n", 1) for m in comparison.index], fontsize=8)
    ax.set_title(title)
    for bar, v in zip(bars, comparison[col]):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, comparison[col].max() * 1.15)
fig.suptitle("Test-set error by model (lower is better)")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "model_comparison.png", dpi=150)
plt.close()
print("Saved model_comparison.png")