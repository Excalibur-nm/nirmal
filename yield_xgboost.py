"""
XGBoost Regression — Paneer Yield Prediction & Maximisation
============================================================
Dataset : RHEMA DAIRY - Paneer Production Reports
Target  : manufacturing_particulars.yield_percentage
Goal    : Predict yield and identify optimal process parameters
         that maximise yield using XGBoost + scipy optimisation.
"""

# ── 1. Imports ────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (saves plots as files)

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize


# ── 2. Load Data ──────────────────────────────────────────────────────────────
df = pd.read_csv(r"C:\Users\janih\Downloads\merged_output (1).csv")
print(f"Raw dataset shape: {df.shape}")          # (rows, cols)


# ── 3. Select Controllable Input Features ────────────────────────────────────
# We only pick parameters that the production team can actually control.
# Leaky columns (e.g., whey qty, production_qty_kg) are excluded because
# they are RESULTS of the process, not inputs to it.

FEATURES = [
    # --- Raw milk quality (can be selected / adjusted) ---
    "input_ingredients.raw_milk.quantity_ltrs",
    "input_ingredients.raw_milk.fat_percentage",
    "input_ingredients.raw_milk.snf_percentage",
    "input_ingredients.raw_milk.acidity",
    "input_ingredients.raw_milk.ph",
    "input_ingredients.raw_milk.temp_celsius",

    # --- SMP (Skim Milk Powder) addition ---
    "input_ingredients.smp.quantity_kg",

    # --- Total paneer milk (combined input) ---
    "input_ingredients.total_paneer_milk.quantity_ltrs",
    "input_ingredients.total_paneer_milk.fat_percentage",
    "input_ingredients.total_paneer_milk.snf_percentage",
    "input_ingredients.total_paneer_milk.acidity",
    "input_ingredients.total_paneer_milk.ph",

    # --- Coagulant process parameters ---
    "coagulant_details.gm_per_liter",
    "coagulant_details.concentration_percentage",
    "coagulant_details.temp_celsius",
    "coagulant_details.coagulation_time_min",
    "coagulant_details.holding_time_min",

    # --- Manufacturing process settings ---
    "manufacturing_particulars.milk_heating_temp_celsius",
    "manufacturing_particulars.coagulation_temp_celsius",
    "manufacturing_particulars.pressing_time_min",
    "manufacturing_particulars.chilled_water_temp_celsius",
    "manufacturing_particulars.holding_time_hrs",
]

# Target variable — what we want to maximise
TARGET = "manufacturing_particulars.yield_percentage"

# Consolidate to just the columns we need
cols_needed = FEATURES + [TARGET]
data = df[cols_needed].copy()
print(f"Working subset shape: {data.shape}")


# ── 4. Clean Data ─────────────────────────────────────────────────────────────
# Drop rows where the target itself is missing (can't train on those)
data.dropna(subset=[TARGET], inplace=True)

# For feature columns, fill missing values with the column median.
# Median is more robust than mean for small datasets with outliers.
for col in FEATURES:
    data[col] = pd.to_numeric(data[col], errors="coerce")   # force numeric
    data[col].fillna(data[col].median(), inplace=True)

print(f"Clean dataset shape: {data.shape}")
print(f"\nYield stats:\n{data[TARGET].describe().round(3)}")


# ── 5. Split Features / Target ────────────────────────────────────────────────
X = data[FEATURES]
y = data[TARGET]

# 80 / 20 train-test split; random_state ensures reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"\nTrain size: {len(X_train)}  |  Test size: {len(X_test)}")


# ── 6. Baseline XGBoost Model ─────────────────────────────────────────────────
# Start with sensible defaults before tuning.
baseline = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0,
)
baseline.fit(X_train, y_train)

y_pred_base = baseline.predict(X_test)
print("\n── Baseline Model Performance ──")
print(f"  MAE  : {mean_absolute_error(y_test, y_pred_base):.4f}%")
print(f"  RMSE : {np.sqrt(mean_squared_error(y_test, y_pred_base)):.4f}%")
print(f"  R²   : {r2_score(y_test, y_pred_base):.4f}")

# 5-fold cross-validated R² on training data (honest estimate for small datasets)
cv_scores = cross_val_score(baseline, X_train, y_train, cv=5, scoring="r2")
print(f"  CV R² (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")


# ── 7. Hyperparameter Tuning with GridSearchCV ────────────────────────────────
# Grid search tests combinations of key hyper-parameters to find the best model.
# n_jobs=-1 uses all CPU cores to speed up the search.
param_grid = {
    "n_estimators":     [100, 200, 300],
    "max_depth":        [3, 4, 5],
    "learning_rate":    [0.01, 0.05, 0.1],
    "subsample":        [0.7, 0.8, 1.0],
    "colsample_bytree": [0.7, 0.8, 1.0],
}

grid_search = GridSearchCV(
    estimator=XGBRegressor(random_state=42, verbosity=0),
    param_grid=param_grid,
    scoring="r2",
    cv=5,
    n_jobs=-1,
    verbose=0,
)
print("\nRunning GridSearchCV (this may take a minute)...")
grid_search.fit(X_train, y_train)

print(f"Best params : {grid_search.best_params_}")
print(f"Best CV R²  : {grid_search.best_score_:.4f}")


# ── 8. Final Tuned Model ──────────────────────────────────────────────────────
best_model = grid_search.best_estimator_
y_pred_tuned = best_model.predict(X_test)

print("\n── Tuned Model Performance on Test Set ──")
mae  = mean_absolute_error(y_test, y_pred_tuned)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_tuned))
r2   = r2_score(y_test, y_pred_tuned)
print(f"  MAE  : {mae:.4f}%")
print(f"  RMSE : {rmse:.4f}%")
print(f"  R²   : {r2:.4f}")


# ── 9. Actual vs Predicted Plot ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Scatter: actual vs predicted
axes[0].scatter(y_test, y_pred_tuned, color="steelblue", alpha=0.7, edgecolors="k", linewidths=0.5)
lims = [min(y_test.min(), y_pred_tuned.min()) - 0.5,
        max(y_test.max(), y_pred_tuned.max()) + 0.5]
axes[0].plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
axes[0].set_xlabel("Actual Yield (%)")
axes[0].set_ylabel("Predicted Yield (%)")
axes[0].set_title(f"Actual vs Predicted  (R²={r2:.3f})")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Residuals
residuals = y_test.values - y_pred_tuned
axes[1].scatter(y_pred_tuned, residuals, color="coral", alpha=0.7, edgecolors="k", linewidths=0.5)
axes[1].axhline(0, color="k", linewidth=1.5, linestyle="--")
axes[1].set_xlabel("Predicted Yield (%)")
axes[1].set_ylabel("Residual (Actual − Predicted)")
axes[1].set_title("Residual Plot")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r"C:\Users\janih\ccc-web\yield_predictions.png", dpi=150)
print("\nSaved → yield_predictions.png")


# ── 10. Feature Importance ────────────────────────────────────────────────────
# 'gain' measures how much each feature contributes to reducing prediction error.
# High gain = high importance = strong lever for improving yield.
importances = pd.Series(
    best_model.feature_importances_,
    index=FEATURES
).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
importances.plot(kind="barh", ax=ax, color="steelblue", edgecolor="k", linewidth=0.5)
ax.set_title("Feature Importance (XGBoost — by Gain)")
ax.set_xlabel("Importance Score")
ax.grid(True, axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(r"C:\Users\janih\ccc-web\feature_importance.png", dpi=150)
print("Saved → feature_importance.png")

# Print top-5 most influential features
top5 = importances.sort_values(ascending=False).head(5)
print("\n── Top 5 Features for Yield ──")
for feat, score in top5.items():
    print(f"  {feat:<55} {score:.4f}")


# ── 11. Maximise Yield via Scipy Optimisation ─────────────────────────────────
# Strategy:
#   - Fix the process to the median operating point as a starting guess.
#   - Define realistic bounds for each controllable parameter.
#   - Use L-BFGS-B (gradient-based optimiser) to minimise NEGATIVE yield
#     (= maximise yield) within those bounds.

# Use median of training data as the starting point
x0 = X_train.median().values.astype(float)

# --- Define realistic bounds for each feature ---
# Format: (min_value, max_value) per feature, in the same order as FEATURES.
# Values estimated from observed data range ± some operational tolerance.
bounds = [
    # raw_milk qty
    (150.0, 500.0),
    # raw_milk fat %
    (3.5,   4.8),
    # raw_milk snf %
    (7.5,   9.0),
    # raw_milk acidity
    (0.10,  0.20),
    # raw_milk ph
    (6.3,   7.0),
    # raw_milk temp
    (3.0,   8.0),
    # smp qty kg
    (5.0,   16.0),
    # total paneer milk qty ltrs
    (150.0, 500.0),
    # total paneer milk fat %
    (2.5,   4.5),
    # total paneer milk snf %
    (9.0,   12.0),
    # total paneer milk acidity
    (0.10,  0.20),
    # total paneer milk ph
    (6.2,   7.0),
    # coagulant gm/ltr
    (4.5,   6.5),
    # coagulant concentration %
    (7.0,   9.0),
    # coagulant temp
    (75.0,  85.0),
    # coagulation time min
    (5.0,   12.0),
    # holding time min
    (1.0,   5.0),
    # milk heating temp
    (88.0,  95.0),
    # coagulation temp
    (82.0,  88.0),
    # pressing time min
    (25.0,  60.0),
    # chilled water temp
    (4.0,   8.0),
    # holding time hrs
    (2.0,   4.0),
]

# Objective: negative yield (we minimise this → maximises yield)
def neg_yield(x):
    x_df = pd.DataFrame([x], columns=FEATURES)
    return -best_model.predict(x_df)[0]

# Run the optimiser
result = minimize(
    fun=neg_yield,
    x0=x0,
    method="L-BFGS-B",
    bounds=bounds,
    options={"maxiter": 2000, "ftol": 1e-9},
)

# Predicted yield at the optimal parameters
optimal_params = result.x
optimal_yield  = -result.fun

print(f"\n── Optimisation Result ──")
print(f"  Predicted maximum yield : {optimal_yield:.2f}%")
print(f"  Current median yield    : {y.median():.2f}%")
print(f"  Potential gain          : +{optimal_yield - y.median():.2f}%")

print("\n── Recommended Optimal Parameter Settings ──")
comparison = pd.DataFrame({
    "Feature":       FEATURES,
    "Current Median": X_train.median().values.round(3),
    "Optimal Value":  optimal_params.round(3),
    "Delta":          (optimal_params - X_train.median().values).round(3),
})
comparison["Importance"] = best_model.feature_importances_
comparison.sort_values("Importance", ascending=False, inplace=True)
print(comparison.to_string(index=False))

# Save comparison table to CSV for reference
comparison.to_csv(r"C:\Users\janih\ccc-web\optimal_parameters.csv", index=False)
print("\nSaved → optimal_parameters.csv")

print("\n── Done ──")
