"""
Feature Engineering
===================
Transforms raw features into model-ready representations:
- Per-90 normalizations
- Age-curve features
- Positional composite scores
- Categorical encoding (one-hot + target encoding for league)
"""

import os
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer that creates all
    engineered features from the raw player DataFrame.
    """

    def __init__(self):
        self.league_means_ = None  # learned during fit (target encoding)

    def fit(self, X: pd.DataFrame, y: pd.Series = None):
        """Learn league target-encoding means from training data."""
        if y is not None and "league" in X.columns:
            combined = X[["league"]].copy()
            combined["target"] = y.values
            self.league_means_ = combined.groupby("league")["target"].mean().to_dict()
            self.global_mean_ = y.mean()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply all feature transformations."""
        df = X.copy()

        # ── Per-90 normalizations ───────────────────────────
        minutes = df["minutes_played"].replace(0, 1)  # avoid div-by-zero
        df["goals_per_90"] = (df["goals"] / minutes * 90).round(3)
        df["assists_per_90"] = (df["assists"] / minutes * 90).round(3)
        df["goal_contributions"] = df["goals"] + df["assists"]
        df["goal_contributions_per_90"] = (df["goal_contributions"] / minutes * 90).round(3)

        # ── Age features ────────────────────────────────────
        df["age_peak_distance"] = (df["age"] - config.PEAK_AGE).abs()
        df["age_squared"] = df["age"] ** 2
        df["is_young_talent"] = (df["age"] <= config.YOUNG_TALENT_THRESHOLD).astype(int)
        df["is_veteran"] = (df["age"] >= config.VETERAN_THRESHOLD).astype(int)

        # ── Composite scores ────────────────────────────────
        df["defensive_score"] = (
            df["tackles_per_game"]
            + df["interceptions_per_game"]
            + df["aerial_duels_won"] * 0.5
        ).round(3)

        df["attacking_score"] = (
            df["goals_per_90"] * 2
            + df["key_passes_per_game"]
            + df["shots_on_target_per_game"]
            + df["dribbles_per_game"] * 0.5
        ).round(3)

        # ── Minutes per appearance ──────────────────────────
        df["minutes_per_appearance"] = (
            df["minutes_played"] / df["appearances"].replace(0, 1)
        ).round(1)

        # ── Cards per appearance ────────────────────────────
        df["cards_per_appearance"] = (
            (df["yellow_cards"] + df["red_cards"] * 2)
            / df["appearances"].replace(0, 1)
        ).round(3)

        # ── League target encoding ──────────────────────────
        if self.league_means_ is not None and "league" in df.columns:
            df["league_encoded"] = df["league"].map(self.league_means_).fillna(self.global_mean_)

        # ── Position one-hot encoding ───────────────────────
        if "position" in df.columns:
            pos_dummies = pd.get_dummies(df["position"], prefix="pos", dtype=int)
            df = pd.concat([df, pos_dummies], axis=1)

        # ── Drop original categorical columns ──────────────
        cols_to_drop = [c for c in ["position", "league"] if c in df.columns]
        df = df.drop(columns=cols_to_drop)

        return df


def get_feature_names(df_transformed: pd.DataFrame) -> list:
    """Return feature column names from a transformed DataFrame."""
    return list(df_transformed.columns)
