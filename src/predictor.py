"""
Player Value Predictor
======================
Reusable prediction class that loads a trained model and feature
engineer, validates inputs, and returns market value predictions.
"""

import os
import numpy as np
import pandas as pd
import joblib

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ── Valid values ─────────────────────────────────────────────
VALID_POSITIONS = ["GK", "CB", "FB", "MF", "AM", "FW"]
VALID_LEAGUES = [
    "Premier League", "La Liga", "Bundesliga", "Serie A",
    "Ligue 1", "Eredivisie", "Liga Portugal", "Other",
]

# ── Position-aware default stats ─────────────────────────────
# Derived from data_generator.py templates (median-like values)
_POSITION_DEFAULTS = {
    "GK": {
        "goals": 0, "assists": 0, "pass_completion": 78.0,
        "tackles_per_game": 0.3, "interceptions_per_game": 0.5,
        "dribbles_per_game": 0.1, "aerial_duels_won": 1.0,
        "key_passes_per_game": 0.3, "shots_on_target_per_game": 0.0,
        "clean_sheets": 8,
    },
    "CB": {
        "goals": 1, "assists": 1, "pass_completion": 84.0,
        "tackles_per_game": 2.5, "interceptions_per_game": 2.0,
        "dribbles_per_game": 0.4, "aerial_duels_won": 4.0,
        "key_passes_per_game": 0.5, "shots_on_target_per_game": 0.2,
        "clean_sheets": 0,
    },
    "FB": {
        "goals": 1, "assists": 3, "pass_completion": 82.0,
        "tackles_per_game": 2.0, "interceptions_per_game": 1.5,
        "dribbles_per_game": 1.2, "aerial_duels_won": 1.5,
        "key_passes_per_game": 1.2, "shots_on_target_per_game": 0.3,
        "clean_sheets": 0,
    },
    "MF": {
        "goals": 3, "assists": 5, "pass_completion": 86.0,
        "tackles_per_game": 1.8, "interceptions_per_game": 1.3,
        "dribbles_per_game": 1.5, "aerial_duels_won": 1.5,
        "key_passes_per_game": 1.8, "shots_on_target_per_game": 0.6,
        "clean_sheets": 0,
    },
    "AM": {
        "goals": 7, "assists": 7, "pass_completion": 83.0,
        "tackles_per_game": 0.8, "interceptions_per_game": 0.6,
        "dribbles_per_game": 2.5, "aerial_duels_won": 1.0,
        "key_passes_per_game": 2.5, "shots_on_target_per_game": 1.2,
        "clean_sheets": 0,
    },
    "FW": {
        "goals": 12, "assists": 4, "pass_completion": 78.0,
        "tackles_per_game": 0.4, "interceptions_per_game": 0.3,
        "dribbles_per_game": 2.0, "aerial_duels_won": 2.5,
        "key_passes_per_game": 1.2, "shots_on_target_per_game": 1.8,
        "clean_sheets": 0,
    },
}

# Shared defaults (position-independent)
_COMMON_DEFAULTS = {
    "age": 26,
    "position": "MF",
    "league": "Other",
    "appearances": 28,
    "minutes_played": 2200,
    "international_caps": 5,
    "contract_years_remaining": 3,
    "yellow_cards": 4,
    "red_cards": 0,
}

# Features expected by the model (order and names)
REQUIRED_FEATURES = [
    "age", "position", "league", "appearances", "minutes_played",
    "international_caps", "contract_years_remaining", "yellow_cards",
    "red_cards", "goals", "assists", "pass_completion",
    "tackles_per_game", "interceptions_per_game", "dribbles_per_game",
    "aerial_duels_won", "key_passes_per_game", "shots_on_target_per_game",
    "clean_sheets",
]


class PlayerPredictor:
    """
    Loads a saved model + feature engineer and predicts player market values.

    Usage:
        predictor = PlayerPredictor()
        value = predictor.predict({"age": 24, "position": "FW", "goals": 15})
    """

    def __init__(
        self,
        model_path: str = None,
        fe_path: str = None,
    ):
        model_path = model_path or os.path.join(config.MODELS_DIR, "best_model.pkl")
        fe_path = fe_path or os.path.join(config.MODELS_DIR, "feature_engineer.pkl")

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}.\n"
                "Run 'python main.py' first to train and save the model."
            )
        if not os.path.exists(fe_path):
            raise FileNotFoundError(
                f"Feature engineer not found at {fe_path}.\n"
                "Run 'python main.py' first to train and save the pipeline."
            )

        self.model = joblib.load(model_path)
        self.fe = joblib.load(fe_path)

    # ── Public API ───────────────────────────────────────────

    def predict(self, player: dict) -> float:
        """
        Predict market value for a single player.

        Args:
            player: dict of raw stats. Missing keys are filled with
                    position-appropriate defaults.

        Returns:
            Predicted market value in EUR (float).
        """
        full = self._fill_defaults(player)
        self._validate(full)
        df = pd.DataFrame([full])
        df_fe = self._transform_and_align(df)
        pred = self.model.predict(df_fe)[0]
        return max(100_000, round(float(pred), -3))  # floor at €100k

    def predict_batch(self, df: pd.DataFrame) -> pd.Series:
        """
        Predict market values for a DataFrame of players.

        Missing columns are filled with position-appropriate defaults.
        Returns a Series of predicted values.
        """
        filled_rows = []
        for _, row in df.iterrows():
            filled = self._fill_defaults(row.to_dict())
            self._validate(filled)
            filled_rows.append(filled)

        df_filled = pd.DataFrame(filled_rows)
        df_fe = self._transform_and_align(df_filled)
        preds = self.model.predict(df_fe)
        return pd.Series(
            [max(100_000, round(float(p), -3)) for p in preds],
            name="predicted_value_eur",
        )

    @staticmethod
    def get_defaults(position: str = "MF") -> dict:
        """
        Return a full dict of default stats for a given position.
        """
        position = position.upper()
        if position not in VALID_POSITIONS:
            raise ValueError(
                f"Invalid position '{position}'. "
                f"Choose from: {', '.join(VALID_POSITIONS)}"
            )
        defaults = dict(_COMMON_DEFAULTS)
        defaults["position"] = position
        defaults.update(_POSITION_DEFAULTS[position])
        return defaults

    # ── Internal ─────────────────────────────────────────────

    # All position dummy columns the model was trained with
    _EXPECTED_POS_COLS = [f"pos_{p}" for p in VALID_POSITIONS]

    def _transform_and_align(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run feature engineering and ensure the resulting DataFrame has
        exactly the columns the model expects (in the right order).

        pd.get_dummies on a subset of positions will omit missing
        position columns — this method adds them as zeros.
        """
        df_fe = self.fe.transform(df)

        # Add any missing position dummy columns
        for col in self._EXPECTED_POS_COLS:
            if col not in df_fe.columns:
                df_fe[col] = 0

        # If the model exposes its training feature names, reorder to match
        if hasattr(self.model, "feature_names_in_"):
            expected = list(self.model.feature_names_in_)
            df_fe = df_fe.reindex(columns=expected, fill_value=0)
        elif hasattr(self.model, "get_booster"):
            # XGBoost: get feature names from the booster
            expected = self.model.get_booster().feature_names
            if expected:
                df_fe = df_fe.reindex(columns=expected, fill_value=0)

        return df_fe

    def _fill_defaults(self, player: dict) -> dict:
        """Merge user-provided values with position-aware defaults."""
        position = player.get("position", _COMMON_DEFAULTS["position"])
        if isinstance(position, str):
            position = position.upper()
        defaults = self.get_defaults(position)
        # User values override defaults
        for key, val in player.items():
            if val is not None:
                defaults[key] = val
        return defaults

    @staticmethod
    def _validate(player: dict):
        """Validate all fields, raise ValueError with clear messages."""
        errors = []

        # Position
        pos = player.get("position", "")
        if pos not in VALID_POSITIONS:
            errors.append(
                f"Invalid position '{pos}'. Choose from: {', '.join(VALID_POSITIONS)}"
            )

        # League
        league = player.get("league", "")
        if league not in VALID_LEAGUES:
            errors.append(
                f"Invalid league '{league}'. Choose from: {', '.join(VALID_LEAGUES)}"
            )

        # Numeric ranges
        _range_checks = {
            "age": (17, 45, "Age must be between 17 and 45"),
            "appearances": (0, 60, "Appearances must be between 0 and 60"),
            "minutes_played": (0, 5400, "Minutes played must be between 0 and 5400"),
            "international_caps": (0, 200, "International caps must be between 0 and 200"),
            "contract_years_remaining": (0, 7, "Contract years must be between 0 and 7"),
            "yellow_cards": (0, 20, "Yellow cards must be between 0 and 20"),
            "red_cards": (0, 10, "Red cards must be between 0 and 10"),
            "goals": (0, 60, "Goals must be between 0 and 60"),
            "assists": (0, 40, "Assists must be between 0 and 40"),
            "pass_completion": (0, 100, "Pass completion must be between 0 and 100"),
            "tackles_per_game": (0, 10, "Tackles per game must be between 0 and 10"),
            "interceptions_per_game": (0, 10, "Interceptions per game must be between 0 and 10"),
            "dribbles_per_game": (0, 15, "Dribbles per game must be between 0 and 15"),
            "aerial_duels_won": (0, 15, "Aerial duels won must be between 0 and 15"),
            "key_passes_per_game": (0, 10, "Key passes per game must be between 0 and 10"),
            "shots_on_target_per_game": (0, 10, "Shots on target per game must be between 0 and 10"),
            "clean_sheets": (0, 50, "Clean sheets must be between 0 and 50"),
        }

        for field, (lo, hi, msg) in _range_checks.items():
            val = player.get(field)
            if val is not None:
                try:
                    num = float(val)
                    if num < lo or num > hi:
                        errors.append(f"{msg} (got {val})")
                except (TypeError, ValueError):
                    errors.append(f"'{field}' must be a number (got '{val}')")

        if errors:
            raise ValueError(
                "Input validation failed:\n  • " + "\n  • ".join(errors)
            )
