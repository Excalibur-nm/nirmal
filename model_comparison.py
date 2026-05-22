"""
ML Model Comparison for Paneer Yield Prediction
================================================
Dataset: 59 rows × 22 features → yield_percentage (continuous)
Characteristics: Small dataset, tabular, regression task

Models explored:
1. XGBoost (current baseline)
2. Random Forest
3. Gradient Boosting (sklearn)
4. LightGBM
5. Ridge Regression
6. Lasso Regression
7. ElasticNet
8. SVR (Support Vector Regression)
9. KNN Regressor
10. Extra Trees
11. AdaBoost
12. Neural Network (MLPRegressor)
"""

import os
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import (
    cross_val_score, RepeatedKFold, LeaveOneOut
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, mean_absolute_error, r2_score

# Models
from xgboost import XGBRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    AdaBoostRegressor,
    BaggingRegressor,
)
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")

# ---------- Load Data ----------
DATA_PATH = os.path.join(os.path.dirname(__file__), "final_csv", "merged_output.csv")

FEATURES = [
    "input_ingredients.raw_milk.quantity_ltrs",
    "input_ingredients.raw_milk.fat_percentage",
    "input_ingredients.raw_milk.snf_percentage",
    "input_ingredients.raw_milk.acidity",
    "input_ingredients.raw_milk.ph",
    "input_ingredients.raw_milk.temp_celsius",
    "input_ingredients.smp.quantity_kg",
    "input_ingredients.total_paneer_milk.quantity_ltrs",
    "input_ingredients.total_paneer_milk.fat_percentage",
    "input_ingredients.total_paneer_milk.snf_percentage",
    "input_ingredients.total_paneer_milk.acidity",
    "input_ingredients.total_paneer_milk.ph",
    "coagulant_details.gm_per_liter",
    "coagulant_details.concentration_percentage",
    "coagulant_details.temp_celsius",
    "coagulant_details.coagulation_time_min",
    "coagulant_details.holding_time_min",
    "manufacturing_particulars.milk_heating_temp_celsius",
    "manufacturing_particulars.coagulation_temp_celsius",
    "manufacturing_particulars.pressing_time_min",
    "manufacturing_particulars.chilled_water_temp_celsius",
    "manufacturing_particulars.holding_time_hrs",
]

TARGET = "manufacturing_particulars.yield_percentage"


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df[FEATURES + [TARGET]].dropna()
    X = df[FEATURES].values
    y = df[TARGET].values
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target range: {y.min():.2f}% – {y.max():.2f}% (mean={y.mean():.2f}%)\n")
    return X, y


def get_models():
    """Return dict of model_name -> pipeline (with scaling where needed)."""
    models = {}

    # Tree-based (no scaling needed)
    models["XGBoost"] = XGBRegressor(
        n_estimators=100, max_depth=3, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0
    )
    models["Random Forest"] = RandomForestRegressor(
        n_estimators=200, max_depth=5, min_samples_leaf=3, random_state=42
    )
    models["Gradient Boosting"] = GradientBoostingRegressor(
        n_estimators=150, max_depth=3, learning_rate=0.1,
        subsample=0.8, random_state=42
    )
    models["Extra Trees"] = ExtraTreesRegressor(
        n_estimators=200, max_depth=5, min_samples_leaf=3, random_state=42
    )
    models["AdaBoost"] = AdaBoostRegressor(
        estimator=DecisionTreeRegressor(max_depth=3),
        n_estimators=100, learning_rate=0.1, random_state=42
    )
    models["Bagging"] = BaggingRegressor(
        estimator=DecisionTreeRegressor(max_depth=4),
        n_estimators=100, random_state=42
    )

    # Linear (need scaling)
    models["Ridge"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0))
    ])
    models["Lasso"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Lasso(alpha=0.1, max_iter=10000))
    ])
    models["ElasticNet"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000))
    ])

    # Distance/kernel based (need scaling)
    models["SVR (RBF)"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVR(kernel="rbf", C=10, epsilon=0.1))
    ])
    models["SVR (Linear)"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVR(kernel="linear", C=1.0))
    ])
    models["KNN (k=5)"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(n_neighbors=5, weights="distance"))
    ])
    models["KNN (k=3)"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsRegressor(n_neighbors=3, weights="distance"))
    ])

    # Neural network
    models["MLP"] = Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(64, 32), activation="relu",
            max_iter=2000, early_stopping=True, random_state=42
        ))
    ])

    return models


def evaluate_models(X, y):
    """Evaluate all models using Repeated K-Fold and LOO CV."""
    models = get_models()

    # For small datasets: Repeated 5-Fold CV gives robust estimates
    cv_rkf = RepeatedKFold(n_splits=5, n_repeats=10, random_state=42)
    # Leave-One-Out for unbiased estimate on tiny datasets
    cv_loo = LeaveOneOut()

    results = []

    print("=" * 75)
    print(f"{'Model':<20} {'R² (5-Fold)':<15} {'MAE (5-Fold)':<15} {'R² (LOO)':<12} {'MAE (LOO)'}")
    print("=" * 75)

    for name, model in models.items():
        # Repeated K-Fold
        r2_scores = cross_val_score(model, X, y, cv=cv_rkf, scoring="r2")
        mae_scores = -cross_val_score(model, X, y, cv=cv_rkf, scoring="neg_mean_absolute_error")

        # Leave-One-Out
        r2_loo = cross_val_score(model, X, y, cv=cv_loo, scoring="r2")
        mae_loo = -cross_val_score(model, X, y, cv=cv_loo, scoring="neg_mean_absolute_error")

        r2_mean = r2_scores.mean()
        r2_std = r2_scores.std()
        mae_mean = mae_scores.mean()
        r2_loo_mean = r2_loo.mean()
        mae_loo_mean = mae_loo.mean()

        results.append({
            "Model": name,
            "R2_KFold_Mean": r2_mean,
            "R2_KFold_Std": r2_std,
            "MAE_KFold": mae_mean,
            "R2_LOO": r2_loo_mean,
            "MAE_LOO": mae_loo_mean,
        })

        print(f"{name:<20} {r2_mean:>6.4f}±{r2_std:.3f}  {mae_mean:>8.4f}%      {r2_loo_mean:>7.4f}    {mae_loo_mean:.4f}%")

    print("=" * 75)

    # Sort by R2 LOO (most honest for small data)
    results_df = pd.DataFrame(results).sort_values("R2_LOO", ascending=False)
    print("\n\n📊 RANKING (by Leave-One-Out R²):")
    print("-" * 60)
    for i, row in results_df.iterrows():
        rank = results_df.index.tolist().index(i) + 1
        print(f"  {rank:>2}. {row['Model']:<20} R²={row['R2_LOO']:.4f}  MAE={row['MAE_LOO']:.4f}%")

    print("\n\n💡 RECOMMENDATIONS for small tabular data (n=59):")
    print("-" * 60)
    print("  • Tree ensembles (XGBoost, RF, GBR) usually dominate on tabular data")
    print("  • Ridge/ElasticNet are strong baselines when n << p is not the issue")
    print("  • KNN can work surprisingly well on small datasets")
    print("  • Neural nets typically need more data (may overfit here)")
    print("  • Consider ensemble stacking of top 3 models for production")

    return results_df


if __name__ == "__main__":
    X, y = load_data()
    results = evaluate_models(X, y)

    # Save results
    results.to_csv(os.path.join(os.path.dirname(__file__), "model_comparison_results.csv"), index=False)
    print("\n✅ Results saved to nirmal/model_comparison_results.csv")
