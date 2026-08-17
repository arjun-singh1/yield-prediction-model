"""
train.py — Model training for Crop Yield Prediction.

Trains three models (Linear Regression, Random Forest, XGBoost) using a
chronological train/test split (train: ≤2017, test: 2018-2020).

Hyperparameter tuning for tree-based models uses RandomizedSearchCV with
TimeSeriesSplit cross-validation on the training set.

The best-performing model is saved to models/best_model.pkl.
All three fitted models are saved for comparison in evaluate.py.
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "crop_yield_cleaned.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# Features used for training — the log-transformed and encoded versions
FEATURE_COLS = [
    "Crop_Year",
    "Crop_encoded",
    "Season_encoded",
    "State_encoded",
    "Annual_Rainfall",
    "Area_log",
    "Production_log",
    "Fertilizer_log",
    "Pesticide_log",
]

TARGET_COL = "Yield"

# Chronological split year — train on everything up to and including 2017,
# test on 2018-2020 to simulate forward-looking prediction.
SPLIT_YEAR = 2017


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load processed data and split chronologically."""
    df = pd.read_csv(PROCESSED_DATA_PATH)
    print(f"[data] Loaded {len(df)} rows, {len(df.columns)} columns")

    train = df[df["Crop_Year"] <= SPLIT_YEAR].copy()
    test = df[df["Crop_Year"] > SPLIT_YEAR].copy()

    print(f"[split] Train: {len(train)} rows (<={SPLIT_YEAR})")
    print(f"[split] Test:  {len(test)} rows ({SPLIT_YEAR + 1}-{df['Crop_Year'].max()})")

    return train, test


def prepare_features(train: pd.DataFrame, test: pd.DataFrame):
    """Extract feature matrices and target vectors."""
    X_train = train[FEATURE_COLS].values
    y_train = train[TARGET_COL].values
    X_test = test[FEATURE_COLS].values
    y_test = test[TARGET_COL].values

    # Scale features for Linear Regression (tree models don't need it,
    # but it doesn't hurt them and simplifies the pipeline)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, y_train, X_test_scaled, y_test, scaler


def train_linear_regression(X_train, y_train):
    """Train a simple Linear Regression as a baseline."""
    print("\n[LR] Training Linear Regression (baseline)...")
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("[LR] Done.")
    return model


def train_random_forest(X_train, y_train):
    """
    Train a Random Forest with RandomizedSearchCV for hyperparameter tuning.
    Uses TimeSeriesSplit for cross-validation to respect temporal ordering.
    """
    print("\n[RF] Training Random Forest with hyperparameter search...")

    param_distributions = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [10, 15, 20, 30, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2", None],
    }

    rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    tscv = TimeSeriesSplit(n_splits=5)

    search = RandomizedSearchCV(
        rf,
        param_distributions,
        n_iter=20,           # 20 random combinations -- enough for this dataset size
        cv=tscv,
        scoring="neg_mean_squared_error",
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)

    print(f"[RF] Best params: {search.best_params_}")
    print(f"[RF] Best CV RMSE: {np.sqrt(-search.best_score_):.4f}")
    return search.best_estimator_


def train_xgboost(X_train, y_train):
    """
    Train an XGBoost regressor with RandomizedSearchCV.
    Uses TimeSeriesSplit for cross-validation.
    """
    print("\n[XGB] Training XGBoost with hyperparameter search...")

    param_distributions = {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [3, 5, 7, 10],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "reg_alpha": [0, 0.1, 1.0],
        "reg_lambda": [1.0, 2.0, 5.0],
    }

    xgb = XGBRegressor(random_state=42, n_jobs=-1, verbosity=0)
    tscv = TimeSeriesSplit(n_splits=5)

    search = RandomizedSearchCV(
        xgb,
        param_distributions,
        n_iter=20,
        cv=tscv,
        scoring="neg_mean_squared_error",
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    search.fit(X_train, y_train)

    print(f"[XGB] Best params: {search.best_params_}")
    print(f"[XGB] Best CV RMSE: {np.sqrt(-search.best_score_):.4f}")
    return search.best_estimator_


def evaluate_model(model, X_test, y_test, name: str) -> dict:
    """Evaluate a single model and return metrics."""
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"  {name:25s} | RMSE: {rmse:10.4f} | MAE: {mae:10.4f} | R²: {r2:.4f}")
    return {"name": name, "rmse": rmse, "mae": mae, "r2": r2}


def main():
    """Run the full training pipeline."""
    print("=" * 60)
    print("CROP YIELD PREDICTION -- MODEL TRAINING")
    print("=" * 60)

    # Load and split data
    train_df, test_df = load_data()
    X_train, y_train, X_test, y_test, scaler = prepare_features(train_df, test_df)

    # Train all three models
    lr_model = train_linear_regression(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)

    # Evaluate on test set
    print("\n" + "=" * 60)
    print("TEST SET RESULTS")
    print("=" * 60)

    results = []
    models = {
        "Linear Regression": lr_model,
        "Random Forest": rf_model,
        "XGBoost": xgb_model,
    }

    for name, model in models.items():
        metrics = evaluate_model(model, X_test, y_test, name)
        results.append(metrics)

    # Find the best model by R²
    best = max(results, key=lambda x: x["r2"])
    best_model_name = best["name"]
    best_model = models[best_model_name]

    print(f"\n[BEST] Best model: {best_model_name} (R2 = {best['r2']:.4f})")

    # Save all models, the scaler, and metadata
    os.makedirs(MODELS_DIR, exist_ok=True)

    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(lr_model, os.path.join(MODELS_DIR, "linear_regression.pkl"))
    joblib.dump(rf_model, os.path.join(MODELS_DIR, "random_forest.pkl"))
    joblib.dump(xgb_model, os.path.join(MODELS_DIR, "xgboost.pkl"))

    # Save feature column names for the app
    joblib.dump(FEATURE_COLS, os.path.join(MODELS_DIR, "feature_cols.pkl"))

    # Save results as JSON for evaluate.py and README
    results_path = os.path.join(MODELS_DIR, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n[save] Models saved to {MODELS_DIR}/")
    print(f"[save] Results saved to {results_path}")
    print("\n[OK] Training complete.")


if __name__ == "__main__":
    main()
