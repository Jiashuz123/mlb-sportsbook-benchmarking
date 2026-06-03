"""Build leakage-safe starting pitcher features.

The current project does not yet include real pitcher game logs. This script is
therefore designed to work in two modes:

1. If `data/processed/pitcher_game_logs.csv` exists, it builds rolling pitcher
   features using only starts before the current game.
2. If pitcher logs are unavailable, it creates neutral placeholder features so
   the enhanced modeling table can be built without leakage.

Expected optional pitcher log columns:
- game_date
- game_pk
- team
- pitcher
- pitcher_hand
- innings_pitched
- earned_runs
- hits_allowed
- walks
- strikeouts
- home_runs
- pitch_count
- is_starting_pitcher
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd


GAMES_PATH = Path("data/processed/games.csv")
PITCHER_LOGS_PATH = Path("data/processed/pitcher_game_logs.csv")
PITCHER_FEATURES_OUTPUT_PATH = Path("data/processed/pitcher_features.csv")

ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team"]
SIDES = ["home", "away"]
DEFAULT_PITCHER = "unknown"
DEFAULT_HAND = "unknown"


def safe_mean(values: list[float], default: float) -> float:
    """Return the mean of a list or a default if it is empty."""
    if not values:
        return default
    return sum(values) / len(values)


def rate(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Calculate a safe rate."""
    if denominator <= 0:
        return default
    return numerator / denominator


def neutral_pitcher_features(side: str) -> dict:
    """Return neutral pitcher features when no prior data is available."""
    return {
        f"{side}_starting_pitcher": DEFAULT_PITCHER,
        f"{side}_pitcher_hand": DEFAULT_HAND,
        f"{side}_pitcher_rest_days": 7,
        f"{side}_pitcher_rolling_era": 4.50,
        f"{side}_pitcher_rolling_whip": 1.30,
        f"{side}_pitcher_rolling_strikeout_rate": 0.22,
        f"{side}_pitcher_rolling_walk_rate": 0.08,
        f"{side}_pitcher_rolling_k_minus_bb_rate": 0.14,
        f"{side}_pitcher_rolling_home_run_rate": 0.03,
        f"{side}_pitcher_rolling_pitch_count": 85.0,
        f"{side}_pitcher_recent_3_start_form": 4.50,
        f"{side}_pitcher_recent_5_start_form": 4.50,
    }


def pitcher_history_features(side: str, pitcher: str, hand: str, history: list[dict], current_date: pd.Timestamp) -> dict:
    """Build pre-game rolling features from prior starts for one pitcher."""
    if not history:
        features = neutral_pitcher_features(side)
        features[f"{side}_starting_pitcher"] = pitcher
        features[f"{side}_pitcher_hand"] = hand
        return features

    last_start_date = history[-1]["game_date"]
    rest_days = (current_date - last_start_date).days
    recent_10 = history[-10:]
    recent_3 = history[-3:]
    recent_5 = history[-5:]

    innings = sum(row["innings_pitched"] for row in recent_10)
    earned_runs = sum(row["earned_runs"] for row in recent_10)
    baserunners = sum(row["hits_allowed"] + row["walks"] for row in recent_10)
    plate_appearance_proxy = sum(
        row["innings_pitched"] * 3 + row["hits_allowed"] + row["walks"] + row["strikeouts"]
        for row in recent_10
    )
    strikeouts = sum(row["strikeouts"] for row in recent_10)
    walks = sum(row["walks"] for row in recent_10)
    home_runs = sum(row["home_runs"] for row in recent_10)

    return {
        f"{side}_starting_pitcher": pitcher,
        f"{side}_pitcher_hand": hand,
        f"{side}_pitcher_rest_days": rest_days,
        f"{side}_pitcher_rolling_era": rate(earned_runs * 9, innings, 4.50),
        f"{side}_pitcher_rolling_whip": rate(baserunners, innings, 1.30),
        f"{side}_pitcher_rolling_strikeout_rate": rate(strikeouts, plate_appearance_proxy, 0.22),
        f"{side}_pitcher_rolling_walk_rate": rate(walks, plate_appearance_proxy, 0.08),
        f"{side}_pitcher_rolling_k_minus_bb_rate": rate(strikeouts - walks, plate_appearance_proxy, 0.14),
        f"{side}_pitcher_rolling_home_run_rate": rate(home_runs, plate_appearance_proxy, 0.03),
        f"{side}_pitcher_rolling_pitch_count": safe_mean([row["pitch_count"] for row in recent_10], 85.0),
        f"{side}_pitcher_recent_3_start_form": safe_mean(
            [rate(row["earned_runs"] * 9, row["innings_pitched"], 4.50) for row in recent_3],
            4.50,
        ),
        f"{side}_pitcher_recent_5_start_form": safe_mean(
            [rate(row["earned_runs"] * 9, row["innings_pitched"], 4.50) for row in recent_5],
            4.50,
        ),
    }


def load_games() -> pd.DataFrame:
    """Load game identifiers."""
    games = pd.read_csv(GAMES_PATH, parse_dates=["game_date"])
    return games.sort_values(["game_date", "game_pk"]).reset_index(drop=True)


def load_pitcher_logs() -> pd.DataFrame:
    """Load optional pitcher game logs."""
    if not PITCHER_LOGS_PATH.exists():
        return pd.DataFrame()

    logs = pd.read_csv(PITCHER_LOGS_PATH, parse_dates=["game_date"])
    required = {
        "game_date",
        "game_pk",
        "team",
        "pitcher",
        "pitcher_hand",
        "innings_pitched",
        "earned_runs",
        "hits_allowed",
        "walks",
        "strikeouts",
        "home_runs",
        "pitch_count",
        "is_starting_pitcher",
    }
    missing = required - set(logs.columns)
    if missing:
        raise ValueError(f"pitcher_game_logs.csv is missing columns: {sorted(missing)}")

    logs = logs[logs["is_starting_pitcher"].astype(bool)].copy()
    numeric_columns = [
        "innings_pitched",
        "earned_runs",
        "hits_allowed",
        "walks",
        "strikeouts",
        "home_runs",
        "pitch_count",
    ]
    for column in numeric_columns:
        logs[column] = pd.to_numeric(logs[column], errors="coerce").fillna(0)
    return logs.sort_values(["game_date", "game_pk"]).reset_index(drop=True)


def build_pitcher_features() -> pd.DataFrame:
    """Build pitcher features one row per game."""
    games = load_games()
    logs = load_pitcher_logs()

    if logs.empty:
        rows = []
        for game in games.itertuples(index=False):
            row = {column: getattr(game, column) for column in ID_COLUMNS}
            for side in SIDES:
                row.update(neutral_pitcher_features(side))
            rows.append(row)
        return pd.DataFrame(rows)

    logs_by_game_team = {
        (row.game_pk, row.team): row
        for row in logs.itertuples(index=False)
    }
    pitcher_histories: dict[str, list[dict]] = defaultdict(list)
    rows = []

    for game in games.itertuples(index=False):
        row = {column: getattr(game, column) for column in ID_COLUMNS}
        for side, team in [("home", game.home_team), ("away", game.away_team)]:
            log_row = logs_by_game_team.get((game.game_pk, team))
            if log_row is None:
                row.update(neutral_pitcher_features(side))
                continue

            pitcher = log_row.pitcher
            hand = log_row.pitcher_hand
            history = pitcher_histories[pitcher]
            row.update(pitcher_history_features(side, pitcher, hand, history, game.game_date))

        rows.append(row)

        for team in [game.home_team, game.away_team]:
            log_row = logs_by_game_team.get((game.game_pk, team))
            if log_row is None:
                continue
            pitcher_histories[log_row.pitcher].append(
                {
                    "game_date": game.game_date,
                    "innings_pitched": float(log_row.innings_pitched),
                    "earned_runs": float(log_row.earned_runs),
                    "hits_allowed": float(log_row.hits_allowed),
                    "walks": float(log_row.walks),
                    "strikeouts": float(log_row.strikeouts),
                    "home_runs": float(log_row.home_runs),
                    "pitch_count": float(log_row.pitch_count),
                }
            )

    return pd.DataFrame(rows)


def save_pitcher_features(features: pd.DataFrame) -> None:
    """Save pitcher features."""
    PITCHER_FEATURES_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(PITCHER_FEATURES_OUTPUT_PATH, index=False)


def main() -> None:
    """Build and save pitcher features."""
    features = build_pitcher_features()
    save_pitcher_features(features)
    print(f"Saved pitcher features to {PITCHER_FEATURES_OUTPUT_PATH}")
    print(f"Shape: {features.shape}")
    if not PITCHER_LOGS_PATH.exists():
        print("WARNING: pitcher_game_logs.csv not found; neutral pitcher placeholders were used.")
    print(features.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
