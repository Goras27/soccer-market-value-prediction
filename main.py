#!/usr/bin/env python3
"""
Soccer Player Market Value Prediction
======================================
End-to-end ML pipeline orchestrator.

Usage:
    python main.py
"""

import os
import sys
import time
import numpy as np
import joblib

# Ensure project root is on the path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import config
from src.data_generator import generate_dataset, save_dataset
from src.data_pipeline import load_data, clean_data, split_data
from src.feature_engineering import FeatureEngineer
from src.model_training import cross_validate_models, train_all_models, save_best_model
from src.evaluation import (
    evaluate_all_models,
    generate_all_eda_plots,
    generate_evaluation_plots,
)


BANNER = """
╔══════════════════════════════════════════════════════════════╗
║     ⚽  Soccer Player Market Value Prediction  ⚽           ║
║     ML-Powered Valuation Engine for Football Analytics      ║
╚══════════════════════════════════════════════════════════════╝
"""


def main():
    t_start = time.time()
    print(BANNER)

    # ── Step 1: Data Generation ──────────────────────────────
    print("━" * 60)
    print("STEP 1 · Data Generation")
    print("━" * 60)
    if not os.path.exists(config.DATA_FILE):
        df_raw = generate_dataset()
        save_dataset(df_raw)
    else:
        print(f"  ✓ Dataset already exists at {config.DATA_FILE}")
        df_raw = load_data(config.DATA_FILE)

    # ── Step 2: EDA Plots ────────────────────────────────────
    print("\n" + "━" * 60)
    print("STEP 2 · Exploratory Data Analysis")
    print("━" * 60)
    generate_all_eda_plots(df_raw)

    # ── Step 3: Data Pipeline ────────────────────────────────
    print("\n" + "━" * 60)
    print("STEP 3 · Data Pipeline (clean → split)")
    print("━" * 60)
    df_clean = clean_data(df_raw)
    X_train, X_test, y_train, y_test = split_data(df_clean)

    # ── Step 4: Feature Engineering ──────────────────────────
    print("\n" + "━" * 60)
    print("STEP 4 · Feature Engineering")
    print("━" * 60)
    fe = FeatureEngineer()
    X_train_fe = fe.fit_transform(X_train, y_train)
    X_test_fe = fe.transform(X_test)

    feature_names = list(X_train_fe.columns)
    print(f"  ✓ {len(feature_names)} features after engineering")
    print(f"    Sample: {feature_names[:8]} …")

    # ── Step 5: Cross-Validation ─────────────────────────────
    print("\n" + "━" * 60)
    print("STEP 5 · Cross-Validation (all models)")
    print("━" * 60)
    cv_results = cross_validate_models(X_train_fe, y_train)

    # ── Step 6: Train All Models ─────────────────────────────
    print("\n" + "━" * 60)
    print("STEP 6 · Model Training + Hyperparameter Tuning")
    print("━" * 60)
    models = train_all_models(X_train_fe, y_train)

    # ── Step 7: Evaluation ───────────────────────────────────
    print("\n" + "━" * 60)
    print("STEP 7 · Test-Set Evaluation")
    print("━" * 60)
    all_scores = evaluate_all_models(models, X_test_fe, y_test)

    # ── Step 8: Plots & Save ─────────────────────────────────
    print("\n" + "━" * 60)
    print("STEP 8 · Visualization & Model Export")
    print("━" * 60)
    generate_evaluation_plots(models, all_scores, X_test_fe, y_test, feature_names)
    best_name, model_path = save_best_model(models, all_scores)

    # Save fitted feature engineer for inference
    fe_path = os.path.join(config.MODELS_DIR, "feature_engineer.pkl")
    joblib.dump(fe, fe_path)
    print(f"  ✓ Feature engineer saved → {fe_path}")

    # ── Summary ──────────────────────────────────────────────
    elapsed = time.time() - t_start
    best_s = all_scores[best_name]
    print("\n" + "═" * 60)
    print("  PIPELINE COMPLETE")
    print("═" * 60)
    print(f"  Best model    : {best_name}")
    print(f"  Test R²       : {best_s['r2']:.4f}")
    print(f"  Test MAE      : €{best_s['mae']:,.0f}")
    print(f"  Test RMSE     : €{best_s['rmse']:,.0f}")
    print(f"  Test MAPE     : {best_s['mape']:.1f}%")
    print(f"  Figures       : {config.FIGURES_DIR}/")
    print(f"  Saved model   : {model_path}")
    print(f"  Total time    : {elapsed:.1f}s")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
