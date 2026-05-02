"""
Model Training
==============
Trains 6 regression models with CV and hyperparameter tuning.
"""

import os, time, warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, GridSearchCV
from xgboost import XGBRegressor
import joblib

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

warnings.filterwarnings("ignore", category=UserWarning)


def _get_base_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=config.RANDOM_SEED),
        "Lasso Regression": Lasso(alpha=1000, max_iter=10000, random_state=config.RANDOM_SEED),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=config.RANDOM_SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=5, learning_rate=0.1, random_state=config.RANDOM_SEED),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, random_state=config.RANDOM_SEED, verbosity=0, n_jobs=-1),
    }


def cross_validate_models(X_train, y_train, cv=config.CV_FOLDS):
    models = _get_base_models()
    results = []
    print(f"\n  {'Model':<25} {'CV R² (mean ± std)':>22}   Time")
    print("  " + "─" * 58)
    for name, model in models.items():
        t0 = time.time()
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
        elapsed = time.time() - t0
        results.append({"model": name, "cv_r2_mean": scores.mean(), "cv_r2_std": scores.std(), "cv_time_sec": round(elapsed, 1)})
        print(f"  {name:<25} {scores.mean():>8.4f} ± {scores.std():.4f}   {elapsed:>5.1f}s")
    return pd.DataFrame(results).sort_values("cv_r2_mean", ascending=False)


def tune_random_forest(X_train, y_train):
    print("\n  ⚙ Tuning Random Forest …")
    grid = GridSearchCV(RandomForestRegressor(random_state=config.RANDOM_SEED, n_jobs=-1), param_grid=config.RF_PARAM_GRID, cv=config.CV_FOLDS, scoring="r2", n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)
    print(f"    Best params: {grid.best_params_}")
    print(f"    Best CV R² : {grid.best_score_:.4f}")
    return grid.best_estimator_


def tune_xgboost(X_train, y_train):
    print("\n  ⚙ Tuning XGBoost …")
    grid = GridSearchCV(XGBRegressor(random_state=config.RANDOM_SEED, verbosity=0, n_jobs=-1), param_grid=config.XGB_PARAM_GRID, cv=config.CV_FOLDS, scoring="r2", n_jobs=-1, verbose=0)
    grid.fit(X_train, y_train)
    print(f"    Best params: {grid.best_params_}")
    print(f"    Best CV R² : {grid.best_score_:.4f}")
    return grid.best_estimator_


def train_all_models(X_train, y_train):
    models = _get_base_models()
    models["Random Forest"] = tune_random_forest(X_train, y_train)
    models["XGBoost"] = tune_xgboost(X_train, y_train)
    for name, model in models.items():
        if name not in ("Random Forest", "XGBoost"):
            print(f"  Training {name} …")
            model.fit(X_train, y_train)
    print("\n  ✓ All 6 models trained")
    return models


def save_best_model(models, scores, output_dir=config.MODELS_DIR):
    os.makedirs(output_dir, exist_ok=True)
    best_name = max(scores, key=lambda k: scores[k]["r2"])
    path = os.path.join(output_dir, "best_model.pkl")
    joblib.dump(models[best_name], path)
    print(f"\n  ✓ Best model saved → {path} ({best_name})")
    return best_name, path
