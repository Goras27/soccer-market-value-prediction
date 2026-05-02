"""
Synthetic Data Generator
========================
Generates ~2,000 realistic soccer player records with statistically
grounded distributions modeled on real Transfermarkt / FIFA data.

The target variable (market_value_eur) is computed via a non-linear
formula with age curves, positional premiums, league multipliers,
and performance bonuses — plus Gaussian noise.
"""

import os
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def _age_curve(age: np.ndarray) -> np.ndarray:
    """
    Bell-shaped age-value curve peaking at PEAK_AGE.
    Returns a multiplier in [0.3, 1.0].
    """
    peak = config.PEAK_AGE
    sigma = 5.0
    curve = np.exp(-0.5 * ((age - peak) / sigma) ** 2)
    return np.clip(curve, 0.3, 1.0)


def _position_stats(position: str, rng: np.random.Generator) -> dict:
    """
    Return a dict of performance stats conditioned on position.
    """
    templates = {
        "GK": {
            "goals": (0.1,), "assists": (0.3,),
            "pass_completion": (78, 6), "tackles_per_game": (0.3, 0.2),
            "interceptions_per_game": (0.5, 0.3), "dribbles_per_game": (0.1, 0.1),
            "aerial_duels_won": (1.0, 0.5), "key_passes_per_game": (0.3, 0.2),
            "shots_on_target_per_game": (0.0, 0.0), "clean_sheets": (8, 4),
        },
        "CB": {
            "goals": (1.5,), "assists": (1.0,),
            "pass_completion": (84, 5), "tackles_per_game": (2.5, 0.8),
            "interceptions_per_game": (2.0, 0.7), "dribbles_per_game": (0.4, 0.2),
            "aerial_duels_won": (4.0, 1.5), "key_passes_per_game": (0.5, 0.3),
            "shots_on_target_per_game": (0.2, 0.15), "clean_sheets": (0,),
        },
        "FB": {
            "goals": (1.5,), "assists": (3.5,),
            "pass_completion": (82, 5), "tackles_per_game": (2.0, 0.7),
            "interceptions_per_game": (1.5, 0.6), "dribbles_per_game": (1.2, 0.5),
            "aerial_duels_won": (1.5, 0.8), "key_passes_per_game": (1.2, 0.5),
            "shots_on_target_per_game": (0.3, 0.2), "clean_sheets": (0,),
        },
        "MF": {
            "goals": (3.5,), "assists": (5.0,),
            "pass_completion": (86, 4), "tackles_per_game": (1.8, 0.6),
            "interceptions_per_game": (1.3, 0.5), "dribbles_per_game": (1.5, 0.6),
            "aerial_duels_won": (1.5, 0.7), "key_passes_per_game": (1.8, 0.7),
            "shots_on_target_per_game": (0.6, 0.3), "clean_sheets": (0,),
        },
        "AM": {
            "goals": (7.0,), "assists": (7.0,),
            "pass_completion": (83, 5), "tackles_per_game": (0.8, 0.4),
            "interceptions_per_game": (0.6, 0.3), "dribbles_per_game": (2.5, 0.8),
            "aerial_duels_won": (1.0, 0.5), "key_passes_per_game": (2.5, 0.8),
            "shots_on_target_per_game": (1.2, 0.5), "clean_sheets": (0,),
        },
        "FW": {
            "goals": (12.0,), "assists": (4.0,),
            "pass_completion": (78, 6), "tackles_per_game": (0.4, 0.3),
            "interceptions_per_game": (0.3, 0.2), "dribbles_per_game": (2.0, 0.7),
            "aerial_duels_won": (2.5, 1.0), "key_passes_per_game": (1.2, 0.5),
            "shots_on_target_per_game": (1.8, 0.6), "clean_sheets": (0,),
        },
    }

    t = templates[position]
    stats = {}

    # Poisson-distributed counts
    stats["goals"] = int(rng.poisson(t["goals"][0]))
    stats["assists"] = int(rng.poisson(t["assists"][0]))

    # Normal-distributed per-game stats
    for key in [
        "pass_completion", "tackles_per_game", "interceptions_per_game",
        "dribbles_per_game", "aerial_duels_won", "key_passes_per_game",
        "shots_on_target_per_game",
    ]:
        mu, sigma = t[key]
        val = rng.normal(mu, sigma)
        stats[key] = round(max(0.0, val), 2)

    # Clean sheets (only meaningful for GK, 0 for outfield)
    if len(t["clean_sheets"]) == 2:
        stats["clean_sheets"] = int(max(0, rng.poisson(t["clean_sheets"][0])))
    else:
        stats["clean_sheets"] = 0

    return stats


def _compute_market_value(row: pd.Series) -> float:
    """
    Compute a realistic market value based on a non-linear formula.
    Base value ~€5M, modulated by age, position, league, performance.
    """
    base = 5_000_000

    # Age curve
    age_mult = _age_curve(np.array([row["age"]]))[0]

    # Position premium
    pos_mult = config.POSITION_VALUE_MULTIPLIERS.get(row["position"], 1.0)

    # League premium
    league_mult = config.LEAGUE_VALUE_MULTIPLIERS.get(row["league"], 0.55)

    # Performance bonus with non-linear interactions
    goals = row["goals"]
    assists = row["assists"]
    perf_bonus = (
        goals * 300_000
        + assists * 200_000
        + row["key_passes_per_game"] * 500_000
        + row["dribbles_per_game"] * 300_000
        + row["pass_completion"] * 10_000
        + row["clean_sheets"] * 250_000
    )

    # Non-linear interaction: goals-in-prime are worth more
    prime_goals_bonus = goals * age_mult * 150_000

    # Creative output interaction: dribbles × key_passes
    creative_bonus = row["dribbles_per_game"] * row["key_passes_per_game"] * 400_000

    # Young talent exponential premium (age <= 21 with high output)
    young_premium = 0
    if row["age"] <= 21:
        young_premium = (goals + assists) ** 1.5 * 200_000

    # International caps (diminishing returns)
    caps_bonus = np.sqrt(row["international_caps"]) * 300_000

    # Contract bonus (more years remaining = higher value)
    contract_mult = 0.80 + 0.06 * row["contract_years_remaining"]

    # Minutes-played threshold: part-timers penalized non-linearly
    minutes_ratio = min(row["minutes_played"] / max(row["appearances"] * 90, 1), 1.0)
    minutes_mult = minutes_ratio ** 0.5  # sqrt so it's non-linear

    value = (
        (base * age_mult * pos_mult * league_mult + perf_bonus
         + prime_goals_bonus + creative_bonus + young_premium + caps_bonus)
        * contract_mult * minutes_mult
    )

    return max(100_000, round(value, -3))  # floor at €100k


def generate_dataset(n: int = config.NUM_PLAYERS, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """
    Generate a DataFrame with n synthetic player records.
    """
    rng = np.random.default_rng(seed)

    records = []
    for i in range(n):
        # Demographics
        age = int(np.clip(rng.normal(26, 4), 17, 40))
        position = rng.choice(config.POSITIONS, p=config.POSITION_WEIGHTS)
        league = rng.choice(config.LEAGUES, p=config.LEAGUE_WEIGHTS)

        # Playing time
        appearances = int(np.clip(rng.normal(28, 8), 1, 50))
        minutes_played = int(np.clip(appearances * rng.normal(78, 12), appearances, appearances * 90))

        # Position-conditioned stats
        stats = _position_stats(position, rng)

        # International caps (skewed — most players have few)
        international_caps = int(max(0, rng.exponential(15)))

        # Contract
        contract_years = int(rng.integers(1, 6))

        # Yellow / red cards
        yellow_cards = int(rng.poisson(4))
        red_cards = int(rng.poisson(0.3))

        record = {
            "player_id": i + 1,
            "age": age,
            "position": position,
            "league": league,
            "appearances": appearances,
            "minutes_played": minutes_played,
            "international_caps": international_caps,
            "contract_years_remaining": contract_years,
            "yellow_cards": yellow_cards,
            "red_cards": red_cards,
            **stats,
        }
        records.append(record)

    df = pd.DataFrame(records)

    # Compute target
    df["market_value_eur"] = df.apply(_compute_market_value, axis=1)

    # Add ~15% multiplicative noise
    noise = rng.lognormal(0, 0.15, size=len(df))
    df["market_value_eur"] = (df["market_value_eur"] * noise).round(-3).astype(int)
    df["market_value_eur"] = df["market_value_eur"].clip(lower=100_000)

    return df


def save_dataset(df: pd.DataFrame, path: str = config.DATA_FILE) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  ✓ Dataset saved → {path}  ({len(df)} players)")


if __name__ == "__main__":
    df = generate_dataset()
    save_dataset(df)
    print(df.describe().round(2))
