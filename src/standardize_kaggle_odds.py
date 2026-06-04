"""Standardize Kaggle MLB Vegas odds into one row per game.

The Kaggle file uses one row per team and does not identify opponents. To
avoid guessing, this script uses data/processed/games.csv as the schedule
authority and joins odds rows to actual games by date, team, home/away side,
and same-day occurrence count for doubleheaders.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


RAW_ODDS_PATH = Path("data/raw/odds/oddsData.csv.zip")
GAMES_PATH = Path("data/processed/games.csv")
OUTPUT_PATH = Path("data/processed/kaggle_market_odds_standardized.csv")
AUDIT_PATH = Path("outputs/kaggle_odds_standardization_audit.txt")

TEAM_CODE_MAP = {
    "ARI": "Arizona Diamondbacks",
    "ATL": "Atlanta Braves",
    "BAL": "Baltimore Orioles",
    "BOS": "Boston Red Sox",
    "CHC": "Chicago Cubs",
    "CIN": "Cincinnati Reds",
    "CLE": "Cleveland Indians",
    "COL": "Colorado Rockies",
    "CWS": "Chicago White Sox",
    "DET": "Detroit Tigers",
    "HOU": "Houston Astros",
    "KC": "Kansas City Royals",
    "LAA": "Los Angeles Angels",
    "LAD": "Los Angeles Dodgers",
    "MIA": "Miami Marlins",
    "MIL": "Milwaukee Brewers",
    "MIN": "Minnesota Twins",
    "NYM": "New York Mets",
    "NYY": "New York Yankees",
    "OAK": "Oakland Athletics",
    "PHI": "Philadelphia Phillies",
    "PIT": "Pittsburgh Pirates",
    "SD": "San Diego Padres",
    "SEA": "Seattle Mariners",
    "SF": "San Francisco Giants",
    "STL": "St. Louis Cardinals",
    "TB": "Tampa Bay Rays",
    "TEX": "Texas Rangers",
    "TOR": "Toronto Blue Jays",
    "WSH": "Washington Nationals",
}


def american_to_implied_prob(odds: float) -> float:
    """Convert American moneyline odds to raw implied probability."""
    if pd.isna(odds):
        return np.nan
    odds = float(odds)
    if odds < 0:
        return -odds / (-odds + 100)
    return 100 / (odds + 100)


def load_raw_odds() -> pd.DataFrame:
    """Load the zipped Kaggle odds CSV."""
    if not RAW_ODDS_PATH.exists():
        raise FileNotFoundError(f"Missing Kaggle odds file: {RAW_ODDS_PATH}")
    with zipfile.ZipFile(RAW_ODDS_PATH) as archive:
        csv_name = next(
            (name for name in archive.namelist() if name.lower().endswith(".csv")),
            archive.namelist()[0],
        )
        with archive.open(csv_name) as file:
            return pd.read_csv(file)


def prepare_odds(raw_odds: pd.DataFrame) -> pd.DataFrame:
    """Clean odds rows and add normalized team names plus occurrence keys."""
    odds = raw_odds.copy()
    odds["game_date"] = pd.to_datetime(odds["date"], errors="coerce").dt.date
    odds["season"] = pd.to_datetime(odds["date"], errors="coerce").dt.year
    odds["team"] = odds["team"].astype(str).str.strip()
    odds["team_full"] = odds["team"].map(TEAM_CODE_MAP)
    odds["line"] = pd.to_numeric(odds["line"], errors="coerce")
    odds["at"] = odds["at"].astype(str).str.strip()
    odds = odds.dropna(subset=["game_date", "team_full", "line"])
    odds = odds[odds["at"].isin(["H", "V"])].copy()
    odds = odds.sort_values(["game_date", "team_full", "at", "gameNumber"]).reset_index(drop=True)
    odds["team_side_occurrence"] = odds.groupby(
        ["game_date", "team_full", "at"]
    ).cumcount()
    return odds


def build_game_side_rows(games: pd.DataFrame) -> pd.DataFrame:
    """Create one home-side and one away-side schedule row for each game."""
    games = games.copy()
    games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce").dt.date
    games = games.sort_values(["game_date", "game_pk"]).reset_index(drop=True)

    home_rows = games[
        ["game_date", "season", "game_pk", "home_team", "away_team"]
    ].copy()
    home_rows["team_full"] = home_rows["home_team"]
    home_rows["at"] = "H"

    away_rows = games[
        ["game_date", "season", "game_pk", "home_team", "away_team"]
    ].copy()
    away_rows["team_full"] = away_rows["away_team"]
    away_rows["at"] = "V"

    sides = pd.concat([home_rows, away_rows], ignore_index=True)
    sides = sides.sort_values(["game_date", "team_full", "at", "game_pk"]).reset_index(drop=True)
    sides["team_side_occurrence"] = sides.groupby(
        ["game_date", "team_full", "at"]
    ).cumcount()
    return sides


def standardize_odds(raw_odds: pd.DataFrame, games: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Pair team odds rows to actual MLB games and return one row per game."""
    odds = prepare_odds(raw_odds)
    game_sides = build_game_side_rows(games)

    merged_sides = game_sides.merge(
        odds[
            [
                "game_date",
                "team_full",
                "at",
                "team_side_occurrence",
                "line",
                "gameNumber",
            ]
        ],
        on=["game_date", "team_full", "at", "team_side_occurrence"],
        how="left",
        validate="one_to_one",
    )
    unpaired_rows = int(merged_sides["line"].isna().sum())

    paired = merged_sides.dropna(subset=["line"]).copy()
    home = paired[paired["at"] == "H"][
        ["game_pk", "game_date", "season", "home_team", "away_team", "line"]
    ].rename(columns={"line": "home_moneyline"})
    away = paired[paired["at"] == "V"][["game_pk", "line"]].rename(
        columns={"line": "away_moneyline"}
    )

    standardized = home.merge(away, on="game_pk", how="inner", validate="one_to_one")
    standardized["raw_home_implied_prob"] = standardized["home_moneyline"].apply(
        american_to_implied_prob
    )
    standardized["raw_away_implied_prob"] = standardized["away_moneyline"].apply(
        american_to_implied_prob
    )
    implied_total = (
        standardized["raw_home_implied_prob"] + standardized["raw_away_implied_prob"]
    )
    standardized["market_home_prob"] = (
        standardized["raw_home_implied_prob"] / implied_total
    )
    standardized["market_away_prob"] = (
        standardized["raw_away_implied_prob"] / implied_total
    )
    standardized["sportsbook"] = "unknown_kaggle_consensus"
    standardized["source"] = "kaggle_mlb_vegas_odds"
    standardized["is_synthetic_odds"] = False

    merge_key_columns = ["game_date", "home_team", "away_team"]
    ambiguous_merge_key = standardized.duplicated(
        subset=merge_key_columns,
        keep=False,
    )
    ambiguous_games_removed = int(ambiguous_merge_key.sum())
    standardized = standardized[~ambiguous_merge_key].copy()

    output_columns = [
        "game_date",
        "season",
        "home_team",
        "away_team",
        "home_moneyline",
        "away_moneyline",
        "market_home_prob",
        "market_away_prob",
        "raw_home_implied_prob",
        "raw_away_implied_prob",
        "sportsbook",
        "source",
        "is_synthetic_odds",
    ]
    return (
        standardized.sort_values(["game_date", "home_team", "away_team"])
        .reset_index(drop=True)[output_columns],
        unpaired_rows,
        ambiguous_games_removed,
    )


def build_audit(
    raw_odds: pd.DataFrame,
    standardized: pd.DataFrame,
    unpaired_rows: int,
    ambiguous_games_removed: int,
) -> str:
    """Build a standardization audit report."""
    duplicate_games = standardized.duplicated(
        subset=["game_date", "home_team", "away_team"]
    ).sum()
    missing_moneylines = standardized[["home_moneyline", "away_moneyline"]].isna().sum().sum()
    warnings = []
    if unpaired_rows:
        warnings.append(f"WARNING: {unpaired_rows} schedule-side rows could not be paired to odds.")
    if duplicate_games:
        warnings.append(f"WARNING: Found {duplicate_games} duplicate standardized games.")
    if missing_moneylines:
        warnings.append(f"WARNING: Found {missing_moneylines} missing standardized moneylines.")
    if len(standardized) < 0.80 * (len(raw_odds) / 2):
        warnings.append("WARNING: Standardized game count is below 80% of raw row pairs.")

    lines = [
        "Kaggle odds standardization audit",
        "=================================",
        "",
        f"Raw row count: {len(raw_odds)}",
        f"Standardized game count: {len(standardized)}",
        f"Date range: {standardized['game_date'].min()} to {standardized['game_date'].max()}",
        f"Seasons covered: {sorted(standardized['season'].dropna().astype(int).unique().tolist())}",
        f"Missing moneyline count: {int(missing_moneylines)}",
        f"Duplicate game count: {int(duplicate_games)}",
        f"Rows that could not be paired: {unpaired_rows}",
        f"Ambiguous duplicate merge-key games removed: {ambiguous_games_removed}",
        "",
        "Sample standardized rows:",
        standardized.head(20).to_string(index=False),
    ]
    if warnings:
        lines.extend(["", "Warnings:", *warnings])
    return "\n".join(lines)


def main() -> None:
    """Run Kaggle odds standardization."""
    raw_odds = load_raw_odds()
    games = pd.read_csv(GAMES_PATH, parse_dates=["game_date"])
    standardized, unpaired_rows, ambiguous_games_removed = standardize_odds(raw_odds, games)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    standardized.to_csv(OUTPUT_PATH, index=False)
    audit = build_audit(raw_odds, standardized, unpaired_rows, ambiguous_games_removed)
    AUDIT_PATH.write_text(audit, encoding="utf-8")

    print(audit)
    print(f"\nSaved standardized Kaggle odds to {OUTPUT_PATH}")
    print(f"Saved audit to {AUDIT_PATH}")


if __name__ == "__main__":
    main()
