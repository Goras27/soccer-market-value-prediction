#!/usr/bin/env python3
"""
Soccer Player Market Value Prediction — Inference CLI
=====================================================
Predict the market value of a soccer player using the trained model.

Three modes:
  1. Interactive (default)  : python predict.py
  2. CLI arguments          : python predict.py --age 24 --position FW --goals 15
  3. Batch CSV              : python predict.py --csv players.csv --output results.csv
"""

import argparse
import os
import sys

import pandas as pd

# Ensure project root is on the path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.predictor import PlayerPredictor, VALID_POSITIONS, VALID_LEAGUES, REQUIRED_FEATURES


# ── Pretty output ────────────────────────────────────────────

def _format_eur(value: float) -> str:
    """Format a number as €X,XXX,XXX."""
    return f"€{value:,.0f}"


def _print_prediction(player: dict, predicted_value: float):
    """Pretty-print a single player prediction."""
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  ⚽  Player Market Value Prediction                         ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()
    print("  Player Profile")
    print("  " + "─" * 40)
    print(f"  {'Position':<28}: {player.get('position', '—')}")
    print(f"  {'Age':<28}: {player.get('age', '—')}")
    print(f"  {'League':<28}: {player.get('league', '—')}")
    print(f"  {'Appearances':<28}: {player.get('appearances', '—')}")
    print(f"  {'Minutes Played':<28}: {player.get('minutes_played', '—')}")
    print(f"  {'Goals':<28}: {player.get('goals', '—')}")
    print(f"  {'Assists':<28}: {player.get('assists', '—')}")
    print(f"  {'International Caps':<28}: {player.get('international_caps', '—')}")
    print(f"  {'Contract Years Remaining':<28}: {player.get('contract_years_remaining', '—')}")
    print(f"  {'Pass Completion %':<28}: {player.get('pass_completion', '—')}")
    print(f"  {'Tackles / Game':<28}: {player.get('tackles_per_game', '—')}")
    print(f"  {'Interceptions / Game':<28}: {player.get('interceptions_per_game', '—')}")
    print(f"  {'Dribbles / Game':<28}: {player.get('dribbles_per_game', '—')}")
    print(f"  {'Aerial Duels Won / Game':<28}: {player.get('aerial_duels_won', '—')}")
    print(f"  {'Key Passes / Game':<28}: {player.get('key_passes_per_game', '—')}")
    print(f"  {'Shots on Target / Game':<28}: {player.get('shots_on_target_per_game', '—')}")
    print(f"  {'Clean Sheets':<28}: {player.get('clean_sheets', '—')}")
    print(f"  {'Yellow Cards':<28}: {player.get('yellow_cards', '—')}")
    print(f"  {'Red Cards':<28}: {player.get('red_cards', '—')}")
    print()
    print("  " + "═" * 40)
    print(f"  💰 Predicted Market Value: {_format_eur(predicted_value)}")
    print("  " + "═" * 40)
    print()


# ── Interactive mode ─────────────────────────────────────────

def _prompt(label: str, default, cast=str, choices=None):
    """Prompt the user for a value with a default."""
    hint = f" [{default}]" if default is not None else ""
    if choices:
        hint = f" ({'/'.join(choices)}){hint}"
    while True:
        raw = input(f"  {label}{hint}: ").strip()
        if not raw:
            return default
        try:
            val = cast(raw)
            if choices and val not in choices:
                print(f"    ⚠ Must be one of: {', '.join(choices)}")
                continue
            return val
        except ValueError:
            print(f"    ⚠ Invalid input — expected {cast.__name__}")


def run_interactive(predictor: PlayerPredictor):
    """Guide the user through entering player stats interactively."""
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║  ⚽  Interactive Player Valuation                            ║")
    print("║  Enter stats below (press Enter to use default)             ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()

    # Get position first (needed for defaults)
    position = _prompt("Position", "MF", str, VALID_POSITIONS)
    defaults = predictor.get_defaults(position)

    player = {"position": position}
    player["age"] = _prompt("Age", defaults["age"], int)
    player["league"] = _prompt("League", defaults["league"], str, VALID_LEAGUES)
    player["appearances"] = _prompt("Appearances", defaults["appearances"], int)
    player["minutes_played"] = _prompt("Minutes Played", defaults["minutes_played"], int)
    player["goals"] = _prompt("Goals", defaults["goals"], int)
    player["assists"] = _prompt("Assists", defaults["assists"], int)
    player["international_caps"] = _prompt("International Caps", defaults["international_caps"], int)
    player["contract_years_remaining"] = _prompt("Contract Years Remaining", defaults["contract_years_remaining"], int)
    player["pass_completion"] = _prompt("Pass Completion %", defaults["pass_completion"], float)
    player["tackles_per_game"] = _prompt("Tackles / Game", defaults["tackles_per_game"], float)
    player["interceptions_per_game"] = _prompt("Interceptions / Game", defaults["interceptions_per_game"], float)
    player["dribbles_per_game"] = _prompt("Dribbles / Game", defaults["dribbles_per_game"], float)
    player["aerial_duels_won"] = _prompt("Aerial Duels Won / Game", defaults["aerial_duels_won"], float)
    player["key_passes_per_game"] = _prompt("Key Passes / Game", defaults["key_passes_per_game"], float)
    player["shots_on_target_per_game"] = _prompt("Shots on Target / Game", defaults["shots_on_target_per_game"], float)
    player["clean_sheets"] = _prompt("Clean Sheets", defaults["clean_sheets"], int)
    player["yellow_cards"] = _prompt("Yellow Cards", defaults["yellow_cards"], int)
    player["red_cards"] = _prompt("Red Cards", defaults["red_cards"], int)

    value = predictor.predict(player)
    _print_prediction(player, value)


# ── CLI argument mode ────────────────────────────────────────

def run_cli(args, predictor: PlayerPredictor):
    """Predict from CLI arguments."""
    player = {}
    # Map argparse namespace to dict, skipping None values
    field_map = {
        "age": "age", "position": "position", "league": "league",
        "appearances": "appearances", "minutes_played": "minutes_played",
        "international_caps": "international_caps",
        "contract_years_remaining": "contract_years_remaining",
        "yellow_cards": "yellow_cards", "red_cards": "red_cards",
        "goals": "goals", "assists": "assists",
        "pass_completion": "pass_completion",
        "tackles_per_game": "tackles_per_game",
        "interceptions_per_game": "interceptions_per_game",
        "dribbles_per_game": "dribbles_per_game",
        "aerial_duels_won": "aerial_duels_won",
        "key_passes_per_game": "key_passes_per_game",
        "shots_on_target_per_game": "shots_on_target_per_game",
        "clean_sheets": "clean_sheets",
    }
    for arg_name, feat_name in field_map.items():
        val = getattr(args, arg_name, None)
        if val is not None:
            player[feat_name] = val

    # Fill defaults and predict
    full_player = predictor._fill_defaults(player)
    value = predictor.predict(player)
    _print_prediction(full_player, value)


# ── Batch CSV mode ───────────────────────────────────────────

def run_batch(csv_path: str, output_path: str, predictor: PlayerPredictor):
    """Predict values for all players in a CSV file."""
    if not os.path.exists(csv_path):
        print(f"  ✗ File not found: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"\n  ✓ Loaded {len(df)} players from {csv_path}")

    preds = predictor.predict_batch(df)
    df["predicted_value_eur"] = preds.values

    if output_path:
        df.to_csv(output_path, index=False)
        print(f"  ✓ Results saved to {output_path}")
    else:
        # Print to stdout
        print()
        print(df.to_string(index=False))

    print(f"\n  Summary:")
    print(f"    Players evaluated : {len(df)}")
    print(f"    Average value     : {_format_eur(preds.mean())}")
    print(f"    Median value      : {_format_eur(preds.median())}")
    print(f"    Min value         : {_format_eur(preds.min())}")
    print(f"    Max value         : {_format_eur(preds.max())}")
    print()


# ── Argument parser ──────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="⚽ Predict soccer player market values using a trained ML model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode (guided prompts)
  python predict.py

  # Quick prediction with key stats (rest auto-filled by position)
  python predict.py --age 22 --position FW --league "Premier League" --goals 18

  # Full specification
  python predict.py --age 24 --position FW --league "La Liga" \\
      --appearances 30 --minutes_played 2400 --goals 15 --assists 7 \\
      --international_caps 12 --contract_years_remaining 4 \\
      --pass_completion 82 --tackles_per_game 0.5

  # Batch prediction from CSV
  python predict.py --csv my_players.csv --output valuations.csv
""",
    )

    # Batch mode
    parser.add_argument("--csv", type=str, help="Path to a CSV file for batch prediction")
    parser.add_argument("--output", "-o", type=str, help="Output CSV path (batch mode only)")

    # Player stats
    parser.add_argument("--age", type=int, help="Player age (17-45)")
    parser.add_argument("--position", type=str, choices=VALID_POSITIONS, help="Playing position")
    parser.add_argument("--league", type=str, help=f"League ({', '.join(VALID_LEAGUES)})")
    parser.add_argument("--appearances", type=int, help="Season appearances")
    parser.add_argument("--minutes_played", type=int, help="Total minutes played")
    parser.add_argument("--goals", type=int, help="Season goals")
    parser.add_argument("--assists", type=int, help="Season assists")
    parser.add_argument("--international_caps", type=int, help="Career international caps")
    parser.add_argument("--contract_years_remaining", type=int, help="Contract years remaining (1-5)")
    parser.add_argument("--pass_completion", type=float, help="Pass completion percentage")
    parser.add_argument("--tackles_per_game", type=float, help="Avg tackles per game")
    parser.add_argument("--interceptions_per_game", type=float, help="Avg interceptions per game")
    parser.add_argument("--dribbles_per_game", type=float, help="Avg dribbles per game")
    parser.add_argument("--aerial_duels_won", type=float, help="Avg aerial duels won per game")
    parser.add_argument("--key_passes_per_game", type=float, help="Avg key passes per game")
    parser.add_argument("--shots_on_target_per_game", type=float, help="Avg shots on target per game")
    parser.add_argument("--clean_sheets", type=int, help="Season clean sheets (mainly GK)")
    parser.add_argument("--yellow_cards", type=int, help="Season yellow cards")
    parser.add_argument("--red_cards", type=int, help="Season red cards")

    return parser


# ── Main ─────────────────────────────────────────────────────

def main():
    parser = build_parser()
    args = parser.parse_args()

    try:
        predictor = PlayerPredictor()
    except FileNotFoundError as e:
        print(f"\n  ✗ {e}")
        sys.exit(1)

    # Determine mode
    try:
        if args.csv:
            run_batch(args.csv, args.output, predictor)
        elif _has_any_player_arg(args):
            run_cli(args, predictor)
        else:
            run_interactive(predictor)
    except ValueError as e:
        print(f"\n  ✗ {e}")
        sys.exit(1)


def _has_any_player_arg(args) -> bool:
    """Check if any player stat was provided via CLI."""
    fields = [
        "age", "position", "league", "appearances", "minutes_played",
        "goals", "assists", "international_caps", "contract_years_remaining",
        "pass_completion", "tackles_per_game", "interceptions_per_game",
        "dribbles_per_game", "aerial_duels_won", "key_passes_per_game",
        "shots_on_target_per_game", "clean_sheets", "yellow_cards", "red_cards",
    ]
    return any(getattr(args, f, None) is not None for f in fields)


if __name__ == "__main__":
    main()
