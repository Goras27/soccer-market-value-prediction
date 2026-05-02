"""
Data Pipeline
=============
Handles loading, cleaning, and splitting the dataset.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_data(path: str = config.DATA_FILE) -> pd.DataFrame:
    """Load the player CSV dataset."""
    df = pd.read_csv(path)
    print(f"  ✓ Loaded {len(df)} records from {os.path.basename(path)}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset:
    - Drop player_id (not a feature)
    - Handle missing values
    - Clip extreme outliers in numeric cols
    """
    df = df.copy()

    # Drop id column
    if "player_id" in df.columns:
        df = df.drop(columns=["player_id"])

    # Fill any NaN numerics with column median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Clip market values at 99.5th percentile to reduce extreme outliers
    cap = df["market_value_eur"].quantile(0.995)
    df["market_value_eur"] = df["market_value_eur"].clip(upper=cap)

    print(f"  ✓ Cleaned data — {len(df)} rows, {len(df.columns)} cols")
    return df


def split_data(
    df: pd.DataFrame,
    target: str = "market_value_eur",
    test_size: float = config.TEST_SIZE,
    seed: int = config.RANDOM_SEED,
):
    """
    Stratified train/test split.
    Stratification uses position bins to ensure balanced representation.
    Returns X_train, X_test, y_train, y_test.
    """
    X = df.drop(columns=[target])
    y = df[target]

    # Stratify by position
    stratify_col = X["position"] if "position" in X.columns else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_col,
    )

    print(f"  ✓ Split → Train: {len(X_train)}, Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test
