"""Train a separate forecasting model using only planned crop and area inputs."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

CAT = ["Crop", "Season", "State"]
NUM = ["Crop_Year", "Area"]
FEATURES = CAT + NUM

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path, help="Original, uncapped agricultural CSV")
    parser.add_argument("--output", type=Path, default=Path("models/forecast"))
    args = parser.parse_args()
    df = pd.read_csv(args.csv)
    for col in CAT:
        df[col] = df[col].str.strip()
    for col in NUM + ["Yield"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Crop_Year", "Yield"]).drop_duplicates()
    df = df[(df.Area > 0) & (df.Yield >= 0)]
    train = df[df.Crop_Year <= 2017].reset_index(drop=True)
    test = df[df.Crop_Year.between(2018, 2020)]
    years = np.sort(train.Crop_Year.unique())
    if len(years) < 6 or test.empty:
        raise ValueError("Expected at least six training years and a 2018–2020 holdout")
    folds = [(np.flatnonzero(train.Crop_Year.isin(years[a])),
              np.flatnonzero(train.Crop_Year.isin(years[b])))
             for a, b in TimeSeriesSplit(n_splits=5).split(years)]
    prep = ColumnTransformer([
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore"))]), CAT),
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUM)])
    candidates = {"median": DummyRegressor(strategy="median"), "ridge": Ridge(),
                  "forest": RandomForestRegressor(n_estimators=30, max_depth=12, random_state=42, n_jobs=1),
                  "xgboost": XGBRegressor(n_estimators=200, max_depth=4, random_state=42, n_jobs=2)}
    scores = {}
    for name, model in candidates.items():
        pipe = Pipeline([("prep", prep), ("model", model)])
        mae = -cross_val_score(pipe, train[FEATURES], train.Yield, cv=folds,
                               scoring="neg_mean_absolute_error", error_score="raise")
        scores[name] = {"cv_mae": float(mae.mean()), "cv_mae_std": float(mae.std())}
    winner = min(scores, key=lambda n: scores[n]["cv_mae"])
    pipe = Pipeline([("prep", prep), ("model", candidates[winner])])
    pipe.fit(train[FEATURES], train.Yield)
    pred = pipe.predict(test[FEATURES])
    report = {"features": FEATURES, "selection": scores, "winner": winner,
              "test_rows": len(test), "test_mae": mean_absolute_error(test.Yield, pred),
              "test_rmse": float(np.sqrt(mean_squared_error(test.Yield, pred))),
              "test_r2": r2_score(test.Yield, pred)}
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, args.output / "pipeline.joblib")
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
