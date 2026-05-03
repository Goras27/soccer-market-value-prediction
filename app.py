#!/usr/bin/env python3
"""
Soccer Player Market Value — Web App
=====================================
Flask API serving the prediction frontend.

Usage:
    python app.py
    Open http://localhost:5000 in your browser
"""

import os
import sys
import logging

from flask import Flask, jsonify, request, send_from_directory

# Ensure project root is on the path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.predictor import PlayerPredictor
from src.scraper import search_players, scrape_player_stats

# ── App setup ────────────────────────────────────────────────

app = Flask(__name__, static_folder="static", static_url_path="/static")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load predictor once at startup
try:
    predictor = PlayerPredictor()
    logger.info("✓ Model and feature engineer loaded successfully")
except FileNotFoundError as e:
    logger.error(f"✗ {e}")
    logger.error("Run 'python main.py' first to train the model.")
    sys.exit(1)


# ── Routes ───────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the frontend."""
    return send_from_directory("static", "index.html")


@app.route("/api/search")
def api_search():
    """
    Search for players by name.
    Query: ?q=mbappe
    Returns: [{"id": "...", "name": "...", "team": "...", "url": "..."}]
    """
    query = request.args.get("q", "").strip()
    if len(query) < 3:
        return jsonify({"error": "Query must be at least 3 characters", "results": []}), 400

    try:
        results = search_players(query)
        return jsonify({"results": results})
    except Exception as e:
        logger.error(f"Search error: {e}")
        return jsonify({"error": str(e), "results": []}), 500


@app.route("/api/predict")
def api_predict():
    """
    Scrape player stats and predict market value.
    Query: ?player_id=42fd9c7f&slug=Kylian-Mbappe
    Optional overrides: &goals=20&age=24 (any model feature)
    """
    player_id = request.args.get("player_id", "").strip()
    slug = request.args.get("slug", "").strip()

    if not player_id or not slug:
        return jsonify({"error": "player_id and slug are required"}), 400

    try:
        # Fetch player stats from ESPN
        league_hint = request.args.get("league_slug", "").strip()
        scraped = scrape_player_stats(player_id, slug, league_hint=league_hint)
        if "error" in scraped:
            return jsonify({"error": scraped["error"]}), 500

        player_info = scraped["player"]
        stats = dict(scraped["stats"])

        # Apply any overrides from query params
        override_fields = [
            "age", "appearances", "minutes_played", "goals", "assists",
            "international_caps", "contract_years_remaining",
            "yellow_cards", "red_cards", "clean_sheets",
        ]
        override_float_fields = [
            "pass_completion", "tackles_per_game", "interceptions_per_game",
            "dribbles_per_game", "aerial_duels_won", "key_passes_per_game",
            "shots_on_target_per_game",
        ]

        for field in override_fields:
            val = request.args.get(field)
            if val is not None:
                try:
                    stats[field] = int(val)
                except ValueError:
                    pass

        for field in override_float_fields:
            val = request.args.get(field)
            if val is not None:
                try:
                    stats[field] = float(val)
                except ValueError:
                    pass

        # Position and league can also be overridden
        if request.args.get("position"):
            stats["position"] = request.args.get("position")
        if request.args.get("league"):
            stats["league"] = request.args.get("league")

        # Run prediction
        predicted_value = predictor.predict(stats)

        # Compute per-90 stats for radar chart
        minutes = max(stats.get("minutes_played", 1), 1)
        appearances = max(stats.get("appearances", 1), 1)
        goals_per_90 = round(stats.get("goals", 0) / minutes * 90, 2)
        assists_per_90 = round(stats.get("assists", 0) / minutes * 90, 2)

        response = {
            "player": player_info,
            "stats": stats,
            "prediction": {
                "predicted_value_eur": predicted_value,
                "predicted_value_formatted": f"€{predicted_value:,.0f}",
            },
            "radar": {
                "labels": [
                    "Goals/90", "Assists/90", "Key Passes/G",
                    "Dribbles/G", "Tackles/G", "Pass %"
                ],
                "values": [
                    goals_per_90,
                    assists_per_90,
                    stats.get("key_passes_per_game", 0),
                    stats.get("dribbles_per_game", 0),
                    stats.get("tackles_per_game", 0),
                    stats.get("pass_completion", 0),
                ],
                "max_values": [1.0, 0.8, 4.0, 5.0, 5.0, 100.0],
            },
        }

        return jsonify(response)

    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


# ── Main ─────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n  ⚽ Soccer Player Market Value Prediction")
    print("  ────────────────────────────────────────")
    print("  Open http://localhost:5050 in your browser\n")
    app.run(debug=True, port=5050)
