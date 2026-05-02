"""
FBref Player Scraper
====================
Scrapes player stats from FBref for use in market value prediction.

Features:
- Search for players by name
- Extract season stats from player profile pages
- Map FBref fields to model features
- In-memory cache with TTL
"""

import re
import time
import logging
from typing import Optional

import requests
from bs4 import BeautifulSoup, Comment
import pandas as pd

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────

FBREF_BASE = "https://fbref.com"
SEARCH_URL = f"{FBREF_BASE}/en/search/search.fcgi"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
}
REQUEST_DELAY = 3  # seconds between FBref requests
CACHE_TTL = 3600  # 1 hour

# Position mapping: FBref position strings → model positions
_POS_MAP = {
    "GK": "GK",
    "DF": "CB", "CB": "CB", "SW": "CB",
    "LB": "FB", "RB": "FB", "WB": "FB", "LWB": "FB", "RWB": "FB",
    "FB": "FB",
    "MF": "MF", "CM": "MF", "DM": "MF", "CDM": "MF",
    "AM": "AM", "CAM": "AM", "LM": "AM", "RM": "AM",
    "LW": "AM", "RW": "AM",
    "FW": "FW", "CF": "FW", "ST": "FW", "SS": "FW",
    "LF": "FW", "RF": "FW",
}

# League mapping: FBref competition names → model leagues
_LEAGUE_MAP = {
    "Premier League": "Premier League",
    "La Liga": "La Liga",
    "Bundesliga": "Bundesliga",
    "Serie A": "Serie A",
    "Ligue 1": "Ligue 1",
    "Eredivisie": "Eredivisie",
    "Primeira Liga": "Liga Portugal",
    "Liga Portugal": "Liga Portugal",
    "Liga NOS": "Liga Portugal",
}

# ── Cache ────────────────────────────────────────────────────

_cache = {}  # key: (player_id, season) → {"data": ..., "ts": time.time()}
_last_request_time = 0


def _rate_limit():
    """Enforce minimum delay between FBref requests."""
    global _last_request_time
    elapsed = time.time() - _last_request_time
    if elapsed < REQUEST_DELAY:
        time.sleep(REQUEST_DELAY - elapsed)
    _last_request_time = time.time()


def _get(url: str, params: dict = None) -> Optional[requests.Response]:
    """GET with rate limiting and error handling."""
    _rate_limit()
    try:
        resp = requests.get(url, headers=HEADERS, params=params, timeout=15)
        resp.raise_for_status()
        return resp
    except requests.RequestException as e:
        logger.error(f"Request failed: {url} — {e}")
        return None


# ── Search ───────────────────────────────────────────────────

def search_players(query: str) -> list:
    """
    Search FBref for players matching the query.

    Returns:
        List of dicts: [{"id": "42fd9c7f", "name": "Kylian Mbappé",
                         "team": "Real Madrid", "url": "...", "extra": "..."}]
    """
    resp = _get(SEARCH_URL, params={"search": query})
    if resp is None:
        return []

    soup = BeautifulSoup(resp.text, "lxml")
    results = []

    # Check if we were redirected directly to a player page
    if "/players/" in resp.url and "/search/" not in resp.url:
        # Direct redirect to a player page
        match = re.search(r"/en/players/([a-f0-9]+)/(.+?)(?:\?|$)", resp.url)
        if match:
            player_id = match.group(1)
            name_slug = match.group(2)
            # Try to get the player name from the page
            h1 = soup.find("h1")
            name = h1.get_text(strip=True) if h1 else name_slug.replace("-", " ")
            # Try to get team info
            team = _extract_team_from_page(soup)
            results.append({
                "id": player_id,
                "name": name,
                "slug": name_slug,
                "team": team or "",
                "url": resp.url,
                "extra": "",
            })
            return results

    # Parse search results page
    # FBref search results are in a div with id "players" or similar
    search_div = soup.find("div", {"id": "players"})
    if search_div is None:
        # Try alternate structure
        search_div = soup.find("div", class_="search-item-name")
        if search_div is None:
            # Try to find any player links on the page
            search_div = soup

    # Find all player links
    player_links = search_div.find_all("a", href=re.compile(r"/en/players/[a-f0-9]+/"))
    seen_ids = set()

    for link in player_links[:15]:  # Limit to 15 results
        href = link.get("href", "")
        match = re.search(r"/en/players/([a-f0-9]+)/(.+?)$", href)
        if not match:
            continue
        player_id = match.group(1)
        if player_id in seen_ids:
            continue
        seen_ids.add(player_id)

        name_slug = match.group(2)
        name = link.get_text(strip=True)

        # Try to get extra info from sibling elements
        extra = ""
        parent = link.find_parent("div", class_="search-item")
        if parent:
            extra_el = parent.find("div", class_="search-item-url")
            if extra_el:
                extra = extra_el.get_text(strip=True)

        results.append({
            "id": player_id,
            "name": name,
            "slug": name_slug,
            "team": "",
            "url": f"{FBREF_BASE}{href}",
            "extra": extra,
        })

    return results


def _extract_team_from_page(soup) -> Optional[str]:
    """Extract the current team name from a player page."""
    # Look for the player info section
    info = soup.find("div", {"id": "meta"})
    if info:
        # Team is usually in a strong tag linking to a squad page
        for link in info.find_all("a", href=re.compile(r"/en/squads/")):
            return link.get_text(strip=True)
    return None


# ── Stat Extraction ──────────────────────────────────────────

def scrape_player_stats(player_id: str, name_slug: str) -> dict:
    """
    Scrape a player's stats from their FBref profile page.

    Args:
        player_id: FBref unique player ID (e.g. "42fd9c7f")
        name_slug: URL slug (e.g. "Kylian-Mbappe")

    Returns:
        Dict with player info and stats mapped to model features.
    """
    # Check cache
    cache_key = (player_id, "latest")
    if cache_key in _cache:
        entry = _cache[cache_key]
        if time.time() - entry["ts"] < CACHE_TTL:
            logger.info(f"Cache hit for {player_id}")
            return entry["data"]

    url = f"{FBREF_BASE}/en/players/{player_id}/{name_slug}"
    resp = _get(url)
    if resp is None:
        return {"error": "Failed to fetch player page"}

    # FBref hides some tables in HTML comments — remove comment markers
    html = resp.text.replace("<!--", "").replace("-->", "")
    soup = BeautifulSoup(html, "lxml")

    # Extract player bio
    player_info = _extract_player_info(soup, resp.url)

    # Extract stats from tables
    stats = _extract_season_stats(soup, player_info.get("position_raw", ""))

    # Map position
    position = _map_position(player_info.get("position_raw", "MF"))
    league = _map_league(stats.get("league_raw", ""))

    # Build the result
    result = {
        "player": {
            "name": player_info.get("name", name_slug.replace("-", " ")),
            "photo_url": player_info.get("photo_url", ""),
            "age": player_info.get("age", 26),
            "position": position,
            "position_raw": player_info.get("position_raw", ""),
            "league": league,
            "league_raw": stats.get("league_raw", ""),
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
            "contract_years_remaining": 3,  # Not on FBref, use default
        },
    }

    # Cache result
    _cache[cache_key] = {"data": result, "ts": time.time()}
    return result


def _extract_player_info(soup, url: str) -> dict:
    """Extract bio info from the player page header."""
    info = {}

    # Name
    h1 = soup.find("h1")
    if h1:
        span = h1.find("span")
        info["name"] = span.get_text(strip=True) if span else h1.get_text(strip=True)

    # Photo
    media = soup.find("div", {"id": "meta"})
    if media:
        img = media.find("img")
        if img and img.get("src"):
            info["photo_url"] = img["src"]

    # Position — in the meta div, usually "Position: FW" or similar
    if media:
        for p in media.find_all("p"):
            text = p.get_text()
            if "Position:" in text:
                # Extract position text after "Position:"
                pos_match = re.search(r"Position:\s*(\S+)", text)
                if pos_match:
                    info["position_raw"] = pos_match.group(1).strip(" ▪")
                break

    # Age / birth date
    if media:
        for p in media.find_all("p"):
            text = p.get_text()
            # Look for age pattern like "Age: 25-123d"
            age_match = re.search(r"Age:\s*(\d+)", text)
            if age_match:
                info["age"] = int(age_match.group(1))
                break
        # Also look in span with id "necro-birth"
        birth_span = media.find("span", {"id": "necro-birth"})
        if birth_span and "age" not in info:
            age_match = re.search(r"\(age\s+(\d+)", birth_span.get_text())
            if age_match:
                info["age"] = int(age_match.group(1))

    # Team
    info["team"] = _extract_team_from_page(soup) or ""

    # Nationality
    if media:
        for p in media.find_all("p"):
            text = p.get_text()
            if "National Team:" in text or "Citizenship:" in text:
                # Find the link text
                link = p.find("a")
                if link:
                    info["nationality"] = link.get_text(strip=True)
                break
        # Alternative: look for flag image
        if "nationality" not in info:
            for p in media.find_all("p"):
                img = p.find("img", class_=re.compile("flag"))
                if img:
                    # Usually the text after the flag
                    span = p.find("span", class_="f-i")
                    if span:
                        next_text = span.next_sibling
                        if next_text and isinstance(next_text, str):
                            info["nationality"] = next_text.strip()
                    # Or try link
                    link = p.find("a", href=re.compile(r"/en/country/"))
                    if link:
                        info["nationality"] = link.get_text(strip=True)
                    break

    return info


def _extract_season_stats(soup, position_raw: str) -> dict:
    """Extract stats from FBref stat tables for the most recent season."""
    stats = {}

    # ── Standard stats table ──────────────────────────────
    std_table = soup.find("table", {"id": "stats_standard"})
    if std_table:
        row = _get_latest_season_row(std_table)
        if row:
            stats["league_raw"] = _safe_text(row, "comp_level") or _safe_text(row, "league")
            stats["appearances"] = _safe_int(row, "games")
            stats["minutes_played"] = _safe_int(row, "minutes")
            stats["goals"] = _safe_int(row, "goals")
            stats["assists"] = _safe_int(row, "assists")
            stats["yellow_cards"] = _safe_int(row, "cards_yellow")
            stats["red_cards"] = _safe_int(row, "cards_red")

    appearances = max(stats.get("appearances", 1), 1)

    # ── Shooting stats ────────────────────────────────────
    shoot_table = soup.find("table", {"id": "stats_shooting"})
    if shoot_table:
        row = _get_latest_season_row(shoot_table)
        if row:
            sot = _safe_int(row, "shots_on_target")
            stats["shots_on_target_per_game"] = round(sot / appearances, 2) if sot else 0.5

    # ── Passing stats ─────────────────────────────────────
    pass_table = soup.find("table", {"id": "stats_passing"})
    if pass_table:
        row = _get_latest_season_row(pass_table)
        if row:
            cmp_pct = _safe_float(row, "passes_pct")
            if cmp_pct is not None:
                stats["pass_completion"] = cmp_pct
            kp = _safe_int(row, "assisted_shots")
            if kp:
                stats["key_passes_per_game"] = round(kp / appearances, 2)

    # ── Defense stats ─────────────────────────────────────
    def_table = soup.find("table", {"id": "stats_defense"})
    if def_table:
        row = _get_latest_season_row(def_table)
        if row:
            tkl = _safe_int(row, "tackles")
            if tkl is not None:
                stats["tackles_per_game"] = round(tkl / appearances, 2)
            inter = _safe_int(row, "interceptions")
            if inter is not None:
                stats["interceptions_per_game"] = round(inter / appearances, 2)

    # ── Possession / Dribbling stats ──────────────────────
    poss_table = soup.find("table", {"id": "stats_possession"})
    if poss_table:
        row = _get_latest_season_row(poss_table)
        if row:
            drib = _safe_int(row, "take_ons_won")  # successful dribbles
            if drib is None:
                drib = _safe_int(row, "dribbles_completed")
            if drib is not None:
                stats["dribbles_per_game"] = round(drib / appearances, 2)
            aerial = _safe_int(row, "aerials_won")
            if aerial is not None:
                stats["aerial_duels_won"] = round(aerial / appearances, 2)

    # ── Misc / GK stats ──────────────────────────────────
    if position_raw and position_raw.upper().startswith("GK"):
        gk_table = soup.find("table", {"id": "stats_keeper"})
        if gk_table:
            row = _get_latest_season_row(gk_table)
            if row:
                cs = _safe_int(row, "gk_clean_sheets")
                if cs is not None:
                    stats["clean_sheets"] = cs

    # ── International caps ────────────────────────────────
    # Try to get from national team stats if available
    nat_table = soup.find("table", {"id": "stats_standard_nt"})
    if nat_table:
        # Sum all caps from national team table
        total_caps = 0
        tbody = nat_table.find("tbody")
        if tbody:
            for row in tbody.find_all("tr"):
                if "thead" in row.get("class", []):
                    continue
                caps = _safe_int(row, "games")
                if caps:
                    total_caps += caps
        if total_caps > 0:
            stats["international_caps"] = total_caps

    return stats


def _get_latest_season_row(table):
    """Get the last non-total row from a FBref stats table (most recent season)."""
    tbody = table.find("tbody")
    if not tbody:
        return None

    rows = []
    for tr in tbody.find_all("tr"):
        classes = tr.get("class", [])
        # Skip header separator rows and total/sum rows
        if "thead" in classes or "group_start" in classes:
            continue
        # Skip rows with "partial" or season total text
        th = tr.find("th")
        if th:
            text = th.get_text(strip=True).lower()
            if text in ("", "season") or "total" in text:
                continue
        rows.append(tr)

    if not rows:
        return None

    # Return the last row (most recent season)
    return rows[-1]


def _safe_text(row, stat_name: str) -> Optional[str]:
    """Safely extract text from a td with data-stat attribute."""
    td = row.find("td", {"data-stat": stat_name})
    if td is None:
        td = row.find("th", {"data-stat": stat_name})
    if td:
        # Check for a link inside
        link = td.find("a")
        if link:
            return link.get_text(strip=True)
        return td.get_text(strip=True)
    return None


def _safe_int(row, stat_name: str) -> Optional[int]:
    """Safely extract an integer from a td."""
    text = _safe_text(row, stat_name)
    if text:
        # Remove commas and try parsing
        text = text.replace(",", "").strip()
        try:
            return int(text)
        except ValueError:
            try:
                return int(float(text))
            except ValueError:
                return None
    return None


def _safe_float(row, stat_name: str) -> Optional[float]:
    """Safely extract a float from a td."""
    text = _safe_text(row, stat_name)
    if text:
        text = text.replace(",", "").replace("%", "").strip()
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _map_position(pos_raw: str) -> str:
    """Map FBref position string to one of our 6 model positions."""
    if not pos_raw:
        return "MF"
    # FBref often uses format like "FW-MF" or "DF"
    parts = re.split(r"[-,/\s▪]+", pos_raw.strip())
    for part in parts:
        part = part.upper().strip()
        if part in _POS_MAP:
            return _POS_MAP[part]
    return "MF"  # default


def _map_league(league_raw: str) -> str:
    """Map FBref competition name to one of our 8 model leagues."""
    if not league_raw:
        return "Other"
    for key, val in _LEAGUE_MAP.items():
        if key.lower() in league_raw.lower():
            return val
    return "Other"
