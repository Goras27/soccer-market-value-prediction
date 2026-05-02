"""
Configuration module for Soccer Player Market Value Prediction.
Centralizes all constants, file paths, and hyperparameter grids.
"""

import os

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
MODELS_DIR = os.path.join(OUTPUT_DIR, "models")

DATA_FILE = os.path.join(DATA_DIR, "players.csv")

# ──────────────────────────────────────────────
# Data Generation
# ──────────────────────────────────────────────
NUM_PLAYERS = 2000
RANDOM_SEED = 42

POSITIONS = ["GK", "CB", "FB", "MF", "AM", "FW"]
POSITION_WEIGHTS = [0.08, 0.18, 0.14, 0.22, 0.16, 0.22]

LEAGUES = [
    "Premier League",
    "La Liga",
    "Bundesliga",
    "Serie A",
    "Ligue 1",
    "Eredivisie",
    "Liga Portugal",
    "Other",
]
LEAGUE_WEIGHTS = [0.20, 0.16, 0.14, 0.14, 0.12, 0.06, 0.05, 0.13]

# Market-value multipliers
LEAGUE_VALUE_MULTIPLIERS = {
    "Premier League": 1.40,
    "La Liga": 1.20,
    "Bundesliga": 1.10,
    "Serie A": 1.05,
    "Ligue 1": 0.95,
    "Eredivisie": 0.70,
    "Liga Portugal": 0.65,
    "Other": 0.55,
}

POSITION_VALUE_MULTIPLIERS = {
    "FW": 1.35,
    "AM": 1.20,
    "MF": 1.00,
    "FB": 0.85,
    "CB": 0.80,
    "GK": 0.65,
}

# ──────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────
TEST_SIZE = 0.20
CV_FOLDS = 5

# ──────────────────────────────────────────────
# Hyperparameter Grids (kept small for speed)
# ──────────────────────────────────────────────
RF_PARAM_GRID = {
    "n_estimators": [200, 400],
    "max_depth": [10, 20, None],
    "min_samples_split": [2, 5],
}

XGB_PARAM_GRID = {
    "n_estimators": [200, 400],
    "max_depth": [4, 6, 8],
    "learning_rate": [0.05, 0.1],
    "subsample": [0.8, 1.0],
}

# ──────────────────────────────────────────────
# Feature Engineering
# ──────────────────────────────────────────────
PEAK_AGE = 27
YOUNG_TALENT_THRESHOLD = 21
VETERAN_THRESHOLD = 32
