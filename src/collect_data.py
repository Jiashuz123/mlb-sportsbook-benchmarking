"""Collect completed MLB regular season games for modeling.

The script pulls game-level results from the public MLB Stats API and writes a
clean CSV that can be used for pre-game win probability modeling.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import requests


SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"
OUTPUT_PATH = Path("data/processed/games.csv")


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Collect completed MLB regular season game results."
    )
    parser.add_argument(
        "--start-season",
        type=int,
        default=2019,
        help="First MLB season to collect.",
    )
    parser.add_argument(
        "--end-season",
        type=int,
        default=2024,
        help="Last MLB season to collect.",
    )
    return parser.parse_args()


def fetch_season_schedule(season: int) -> dict:
    """Fetch one season of MLB regular season games from the MLB Stats API."""
    params = {
        "sportId": 1,
        "season": season,
        "gameType": "R",
    }
    response = requests.get(SCHEDULE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def is_completed_game(game: dict) -> bool:
    """Return True when a schedule entry is a completed game."""
    status = game.get("status", {})
    return status.get("abstractGameState") == "Final"


def parse_game(game: dict, season: int) -> dict:
    """Convert one MLB Stats API game object into a flat row."""
    teams = game.get("teams", {})
    home = teams.get("home", {})
    away = teams.get("away", {})

    return {
        "game_date": game.get("officialDate"),
        "season": season,
        "game_pk": game.get("gamePk"),
        "home_team": home.get("team", {}).get("name"),
        "away_team": away.get("team", {}).get("name"),
        "home_score": home.get("score"),
        "away_score": away.get("score"),
    }


def collect_games(start_season: int, end_season: int) -> pd.DataFrame:
    """Collect completed regular season games for the requested seasons."""
    if start_season > end_season:
        raise ValueError("--start-season must be less than or equal to --end-season")

    rows = []
    for season in range(start_season, end_season + 1):
        schedule = fetch_season_schedule(season)
        season_games = [
            parse_game(game, season)
            for date_info in schedule.get("dates", [])
            for game in date_info.get("games", [])
            if is_completed_game(game)
        ]
        rows.extend(season_games)
        print(f"{season}: collected {len(season_games)} completed regular season games")

    return pd.DataFrame(rows)


def clean_games(games: pd.DataFrame) -> pd.DataFrame:
    """Clean raw game rows and create modeling columns."""
    if games.empty:
        raise ValueError("No games were collected.")

    games = games.copy()

    games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce").dt.date
    games["home_score"] = pd.to_numeric(games["home_score"], errors="coerce")
    games["away_score"] = pd.to_numeric(games["away_score"], errors="coerce")

    # Completed games should have scores; drop anything incomplete or malformed.
    games = games.dropna(subset=["game_date", "home_score", "away_score"])
    games["home_score"] = games["home_score"].astype(int)
    games["away_score"] = games["away_score"].astype(int)
    games["home_win"] = (games["home_score"] > games["away_score"]).astype(int)

    games = games.drop_duplicates()
    if "game_pk" in games.columns:
        games = games.drop_duplicates(subset=["game_pk"])

    games = games.sort_values(["game_date", "game_pk"]).reset_index(drop=True)

    return games[
        [
            "game_date",
            "season",
            "game_pk",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "home_win",
        ]
    ]


def validate_games(games: pd.DataFrame) -> None:
    """Run basic validation checks on the cleaned game dataset."""
    if not set(games["home_win"].unique()).issubset({0, 1}):
        raise ValueError("home_win contains values other than 0 and 1.")

    if games["game_date"].isna().any():
        raise ValueError("game_date contains missing values.")

    if not pd.api.types.is_numeric_dtype(games["home_score"]):
        raise ValueError("home_score is not numeric.")

    if not pd.api.types.is_numeric_dtype(games["away_score"]):
        raise ValueError("away_score is not numeric.")

    if "game_pk" in games.columns and games["game_pk"].notna().any():
        duplicate_ids = games["game_pk"].dropna().duplicated().sum()
        if duplicate_ids:
            raise ValueError(f"Found {duplicate_ids} duplicate game_pk values.")


def save_games(games: pd.DataFrame, output_path: Path = OUTPUT_PATH) -> None:
    """Save cleaned games to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    games.to_csv(output_path, index=False)


def main() -> None:
    """Collect, clean, validate, and save MLB regular season games."""
    args = parse_args()
    raw_games = collect_games(args.start_season, args.end_season)
    games = clean_games(raw_games)
    validate_games(games)
    save_games(games)

    print(f"Saved {len(games)} games to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
