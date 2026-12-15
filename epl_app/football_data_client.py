"""
Client for football-data.org (v4) — free tier.
Docs: https://docs.football-data.org/general/v4/index.html

Free tier covers: competitions, standings, matches, scorers, teams.
Rate limit on free tier is ~10 requests/minute, so we add a tiny in-memory
cache to avoid hammering the API for repeated questions.
"""
import time
from typing import Any, Dict, Optional

import requests

from epl_app.config import settings
from epl_app.logger import get_logger

logger = get_logger("football_data_client")

_CACHE: Dict[str, Dict[str, Any]] = {}
_CACHE_TTL_SECONDS = 60 * 5  # 5 minutes — standings don't change second to second


class FootballDataError(Exception):
    pass


def _get(path: str, params: Optional[dict] = None) -> dict:
    if not settings.FOOTBALL_DATA_API_KEY:
        raise FootballDataError(
            "FOOTBALL_DATA_API_KEY is not set. Get a free key at "
            "https://www.football-data.org/client/register and add it to .env"
        )

    cache_key = f"{path}?{params}"
    cached = _CACHE.get(cache_key)
    if cached and (time.time() - cached["ts"]) < _CACHE_TTL_SECONDS:
        logger.info(f"Cache hit for {cache_key}")
        return cached["data"]

    url = f"{settings.FOOTBALL_DATA_BASE_URL}{path}"
    headers = {"X-Auth-Token": settings.FOOTBALL_DATA_API_KEY}

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=15)
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        logger.error(f"football-data.org request failed: {e}")
        raise FootballDataError(f"football-data.org request failed: {e}") from e

    data = resp.json()
    _CACHE[cache_key] = {"data": data, "ts": time.time()}
    return data


def get_standings() -> dict:
    """Return the current Premier League table."""
    return _get(f"/competitions/{settings.PL_COMPETITION_CODE}/standings")


def get_scorers(limit: int = 10) -> dict:
    """Return top scorers for the current PL season."""
    return _get(
        f"/competitions/{settings.PL_COMPETITION_CODE}/scorers",
        params={"limit": limit},
    )


def get_matches(status: Optional[str] = None, matchday: Optional[int] = None) -> dict:
    """Return PL matches, optionally filtered by status (SCHEDULED, LIVE,
    IN_PLAY, PAUSED, FINISHED, POSTPONED, SUSPENDED, CANCELED) or matchday.
    """
    params = {}
    if status:
        params["status"] = status
    if matchday:
        params["matchday"] = matchday
    return _get(f"/competitions/{settings.PL_COMPETITION_CODE}/matches", params=params)


def get_team(team_id: int) -> dict:
    return _get(f"/teams/{team_id}")


def summarize_standings(data: dict) -> str:
    """Turn the raw standings JSON into a compact text table for LLM context."""
    try:
        table = data["standings"][0]["table"]
    except (KeyError, IndexError):
        return "No standings data available."

    lines = ["Pos | Club | Played | Won | Drawn | Lost | GD | Points"]
    for row in table:
        team = row["team"]["name"]
        lines.append(
            f"{row['position']} | {team} | {row['playedGames']} | {row['won']} | "
            f"{row['draw']} | {row['lost']} | {row['goalDifference']} | {row['points']}"
        )
    return "\n".join(lines)


def summarize_scorers(data: dict) -> str:
    try:
        scorers = data["scorers"]
    except KeyError:
        return "No scorer data available."

    lines = ["Rank | Player | Club | Goals"]
    for i, s in enumerate(scorers, start=1):
        player = s["player"]["name"]
        team = s["team"]["name"]
        goals = s.get("goals", "N/A")
        lines.append(f"{i} | {player} | {team} | {goals}")
    return "\n".join(lines)
