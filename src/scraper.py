"""
ESPN Player Data Fetcher
========================
Fetches player stats from ESPN's public API for use in market value prediction.

Features:
- Search for players by name via ESPN search API
- Fetch season stats from ESPN player overview endpoint
- Map ESPN fields to model features
- In-memory cache with TTL

No API key required — uses ESPN's public web API.
"""

import re
import time
import logging
from typing import Optional

import requests

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────

ESPN_SEARCH_URL = "https://site.api.espn.com/apis/common/v3/search"
ESPN_ATHLETE_URL = "https://site.web.api.espn.com/apis/common/v3/sports/soccer/{league}/athletes/{player_id}"
ESPN_OVERVIEW_URL = "https://site.web.api.espn.com/apis/common/v3/sports/soccer/{league}/athletes/{player_id}/overview"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Accept": "application/json",
}

CACHE_TTL = 3600  # 1 hour

# ── League mapping ───────────────────────────────────────────

# ESPN league slug → model league name
_ESPN_LEAGUE_MAP = {
    "eng.1": "Premier League",
    "eng.2": "Other",
    "esp.1": "La Liga",
    "ger.1": "Bundesliga",
    "ita.1": "Serie A",
    "fra.1": "Ligue 1",
    "ned.1": "Eredivisie",
    "por.1": "Liga Portugal",
    "usa.1": "Other",
}

# ESPN position abbreviations → model positions
_ESPN_POS_MAP = {
    "G": "GK", "GK": "GK",
    "D": "CB", "DF": "CB",
    "M": "MF", "MF": "MF",
    "F": "FW", "FW": "FW",
}

# Major domestic league slugs to check for stats
_DOMESTIC_LEAGUES = ["eng.1", "esp.1", "ger.1", "ita.1", "fra.1", "ned.1", "por.1", "usa.1"]

# ── Cache ────────────────────────────────────────────────────

_cache = {}


def _get_json(url: str, params: dict = None) -> Optional[dict]:
    """GET JSON with error handling."""
    try:
        resp = requests.get(url, headers=HEADERS, params=params, timeout=15)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        logger.error(f"Request failed: {url} — {e}")
        return None


# ── Search ───────────────────────────────────────────────────

def search_players(query: str) -> list:
    """
    Search for soccer players by name.

    Returns list of dicts:
        [{"id": "253989", "name": "Erling Haaland", "team": "Manchester City",
          "league_slug": "eng.1", "photo_url": "..."}]
    """
    data = _get_json(ESPN_SEARCH_URL, params={
        "query": query,
        "limit": 10,
        "type": "player",
        "sport": "soccer",
    })

    if not data:
        return []

    results = []
    seen_ids = set()

    for item in data.get("items", []):
        player_id = item.get("id")
        if not player_id or player_id in seen_ids:
            continue
        seen_ids.add(player_id)

        # Determine the league slug
        league_slug = item.get("league", "eng.1")

        # Get team name from leagueRelationships
        team = ""
        for rel in item.get("leagueRelationships", []):
            if rel.get("type") == "league":
                # This is a league, not a team
                pass

        # Try to get team from item directly
        team = ""
        if "team" in item and isinstance(item["team"], dict):
            team = item["team"].get("displayName", "")

        results.append({
            "id": player_id,
            "name": item.get("displayName", ""),
            "slug": player_id,  # ESPN uses numeric IDs
            "team": team,
            "league_slug": league_slug,
            "url": "",
            "extra": item.get("league", ""),
        })

    return results


# ── Stat Extraction ──────────────────────────────────────────

def scrape_player_stats(player_id: str, name_slug: str = "", league_hint: str = "") -> dict:
    """
    Fetch a player's stats from ESPN APIs.

    Args:
        player_id: ESPN player ID (e.g. "253989")
        name_slug: Unused (kept for API compatibility), ESPN uses numeric IDs
        league_hint: Optional ESPN league slug hint from search (e.g. "eng.1")

    Returns:
        Dict with player info and stats mapped to model features.
    """
    # Check cache
    cache_key = player_id
    if cache_key in _cache:
        entry = _cache[cache_key]
        if time.time() - entry["ts"] < CACHE_TTL:
            logger.info(f"Cache hit for {player_id}")
            return entry["data"]

    # Step 1: Find which league slug to use
    # Try the hint first, then search major leagues
    league_slug = None
    if league_hint:
        url = ESPN_ATHLETE_URL.format(league=league_hint, player_id=player_id)
        if _get_json(url) is not None:
            league_slug = league_hint
    if not league_slug:
        league_slug = _find_player_league(player_id)
    if not league_slug:
        league_slug = "eng.1"  # fallback

    # Step 2: Get player bio
    athlete_url = ESPN_ATHLETE_URL.format(league=league_slug, player_id=player_id)
    athlete_data = _get_json(athlete_url)

    if not athlete_data:
        return {"error": f"Could not fetch player data for ID {player_id}"}

    athlete = athlete_data.get("athlete", athlete_data)

    # Step 3: Get player stats
    overview_url = ESPN_OVERVIEW_URL.format(league=league_slug, player_id=player_id)
    overview_data = _get_json(overview_url)

    # Extract bio
    player_info = _extract_bio(athlete)

    # Extract stats from overview
    stats = _extract_stats(overview_data, player_info.get("position", "MF"))

    # Map league
    league = _ESPN_LEAGUE_MAP.get(league_slug, "Other")
    position = player_info.get("position", "MF")

    # Build result
    result = {
        "player": {
            "name": player_info.get("name", "Unknown"),
            "photo_url": player_info.get("photo_url", ""),
            "age": player_info.get("age", 26),
            "position": position,
            "position_raw": player_info.get("position_raw", ""),
            "league": league,
            "league_raw": league_slug,
            "team": player_info.get("team", ""),
            "nationality": player_info.get("nationality", ""),
        },
        "stats": {
            "age": player_info.get("age", 26),
            "position": position,
            "league": league,
            "appearances": stats.get("appearances", 0),
            "minutes_played": stats.get("minutes_played", 0),
            "goals": stats.get("goals", 0),
            "assists": stats.get("assists", 0),
            "yellow_cards": stats.get("yellow_cards", 0),
            "red_cards": stats.get("red_cards", 0),
            "pass_completion": stats.get("pass_completion", 80.0),
            "tackles_per_game": stats.get("tackles_per_game", 1.0),
            "interceptions_per_game": stats.get("interceptions_per_game", 0.5),
            "dribbles_per_game": stats.get("dribbles_per_game", 1.0),
            "aerial_duels_won": stats.get("aerial_duels_won", 1.0),
            "key_passes_per_game": stats.get("key_passes_per_game", 1.0),
            "shots_on_target_per_game": stats.get("shots_on_target_per_game", 0.5),
            "clean_sheets": stats.get("clean_sheets", 0),
            "international_caps": stats.get("international_caps", 5),
            "contract_years_remaining": 3,  # Not available from ESPN
        },
    }

    # Cache
    _cache[cache_key] = {"data": result, "ts": time.time()}
    return result


def _find_player_league(player_id: str) -> Optional[str]:
    """Try to find which major domestic league this player is in."""
    # Try each major league
    for slug in _DOMESTIC_LEAGUES:
        url = ESPN_ATHLETE_URL.format(league=slug, player_id=player_id)
        try:
            resp = requests.get(url, headers=HEADERS, timeout=8)
            if resp.status_code == 200:
                return slug
        except requests.RequestException:
            continue
    return None


def _extract_bio(athlete: dict) -> dict:
    """Extract biographical info from ESPN athlete data."""
    info = {}

    info["name"] = athlete.get("displayName", "")
    info["age"] = athlete.get("age", 26)

    # Position
    pos_data = athlete.get("position", {})
    if isinstance(pos_data, dict):
        pos_raw = pos_data.get("abbreviation", "MF")
    else:
        pos_raw = str(pos_data)
    info["position_raw"] = pos_raw
    info["position"] = _ESPN_POS_MAP.get(pos_raw.upper(), "MF")

    # Team
    team_data = athlete.get("team", {})
    if isinstance(team_data, dict):
        info["team"] = team_data.get("displayName", "")
    else:
        info["team"] = ""

    # Nationality
    info["nationality"] = athlete.get("citizenship", "")

    # Photo
    headshot = athlete.get("headshot", {})
    if isinstance(headshot, dict):
        info["photo_url"] = headshot.get("href", "")
    else:
        info["photo_url"] = ""

    # Try statsSummary for photo if headshot not available
    if not info["photo_url"]:
        for link in athlete.get("links", []):
            if isinstance(link, dict) and "playercard" in str(link.get("rel", [])):
                # Construct ESPN headshot URL from player ID
                info["photo_url"] = f"https://a.espncdn.com/i/headshots/soccer/players/full/{athlete.get('id', '')}.png"
                break

    if not info["photo_url"] and athlete.get("id"):
        info["photo_url"] = f"https://a.espncdn.com/i/headshots/soccer/players/full/{athlete['id']}.png"

    return info


def _extract_stats(overview_data: dict, position: str) -> dict:
    """Extract season stats from ESPN overview data."""
    stats = {}

    if not overview_data:
        return stats

    statistics = overview_data.get("statistics", {})
    stat_names = statistics.get("names", [])
    splits = statistics.get("splits", [])

    if not stat_names or not splits:
        return stats

    # Find the primary domestic league split
    # Prioritize major domestic league data
    domestic_split = None
    total_intl_caps = 0

    for split in splits:
        league_slug = split.get("leagueSlug", "")

        # Count international caps
        if "friendly" in league_slug.lower() or split.get("teamSlug", "").lower() in [
            "nor", "eng", "fra", "ger", "esp", "ita", "bra", "arg", "por", "ned",
            "bel", "uru", "col", "usa", "jpn", "kor", "sen", "mar", "civ"
        ]:
            # This might be an international team
            if split.get("teamId") != splits[0].get("teamId") if splits else True:
                idx = _stat_index(stat_names, "starts")
                if idx is not None:
                    val = _safe_stat_int(split.get("stats", []), idx)
                    if val:
                        total_intl_caps += val

        # Find the main domestic league
        if league_slug in ["eng.1", "esp.1", "ger.1", "ita.1", "fra.1", "ned.1", "por.1"]:
            domestic_split = split

    if not domestic_split:
        # Fall back to the split with the most appearances
        best_apps = 0
        for split in splits:
            idx = _stat_index(stat_names, "starts")
            if idx is not None:
                apps = _safe_stat_int(split.get("stats", []), idx) or 0
                if apps > best_apps:
                    best_apps = apps
                    domestic_split = split

    if not domestic_split:
        return stats

    split_stats = domestic_split.get("stats", [])

    # Map ESPN stat names to our features
    def get(name):
        idx = _stat_index(stat_names, name)
        if idx is not None:
            return _safe_stat_int(split_stats, idx)
        return None

    appearances = get("starts") or 0
    stats["appearances"] = appearances
    stats["minutes_played"] = appearances * 78  # Estimate ~78 min per appearance
    stats["goals"] = get("totalGoals") or 0
    stats["assists"] = get("goalAssists") or 0
    stats["yellow_cards"] = get("yellowCards") or 0
    stats["red_cards"] = get("redCards") or 0

    # Per-game stats from available data
    apps = max(appearances, 1)

    shots_total = get("totalShots") or 0
    shots_on_target = get("shotsOnTarget") or 0
    stats["shots_on_target_per_game"] = round(shots_on_target / apps, 2)

    # Fouls committed as a rough proxy for tackles engagement
    fouls = get("foulsCommitted") or 0
    stats["tackles_per_game"] = round(max(0.3, fouls / apps * 0.8), 2)  # rough proxy

    # These aren't available in ESPN basic stats — use position defaults
    from src.predictor import PlayerPredictor
    defaults = PlayerPredictor.get_defaults(position)
    stats.setdefault("pass_completion", defaults.get("pass_completion", 80.0))
    stats.setdefault("interceptions_per_game", defaults.get("interceptions_per_game", 0.5))
    stats.setdefault("dribbles_per_game", defaults.get("dribbles_per_game", 1.0))
    stats.setdefault("aerial_duels_won", defaults.get("aerial_duels_won", 1.0))
    stats.setdefault("key_passes_per_game", defaults.get("key_passes_per_game", 1.0))
    stats.setdefault("clean_sheets", 0 if position != "GK" else 8)

    # International caps
    if total_intl_caps > 0:
        stats["international_caps"] = total_intl_caps
    else:
        stats["international_caps"] = 5  # default

    return stats


def _stat_index(names: list, target: str) -> Optional[int]:
    """Find the index of a stat name in the names list."""
    try:
        return names.index(target)
    except ValueError:
        return None


def _safe_stat_int(stats: list, idx: int) -> Optional[int]:
    """Safely get an integer value from a stats array."""
    if idx is not None and idx < len(stats):
        try:
            return int(stats[idx])
        except (ValueError, TypeError):
            return None
    return None
