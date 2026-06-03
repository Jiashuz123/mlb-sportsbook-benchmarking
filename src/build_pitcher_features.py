"""Build leakage-safe starting pitcher features.

If `data/processed/pitcher_game_logs.csv` is missing, neutral placeholders are
created and clearly labeled. Placeholder pitcher features should not be used for
performance claims.

Expected real log columns:
- game_date
- game_pk
- team
- pitcher_name
- is_starter
- innings_pitched
- earned_runs
- strikeouts
- walks
- hits_allowed
- home_runs_allowed
- pitches_thrown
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


def safe_rate(numerator: float, denominator: float, default: float) -> float:
    """Calculate a rate with a default for zero denominator."""
    if denominator <= 0:
        return default
    return numerator / denominator


def mean(values: list[float], default: float) -> float:
    """Return a simple mean or default."""
    if not values:
        return default
    return sum(values) / len(values)


def neutral_pitcher_features(side: str) -> dict:
    """Return neutral starter features."""
    return {
        f"{side}_starting_pitcher": "unknown",
        f"{side}_starter_rest_days": 7,
        f"{side}_starter_rolling_era_5": 4.50,
        f"{side}_starter_rolling_whip_5": 1.30,
        f"{side}_starter_rolling_k_per_9_5": 8.0,
        f"{side}_starter_rolling_bb_per_9_5": 3.0,
        f"{side}_starter_rolling_hr_per_9_5": 1.1,
        f"{side}_starter_avg_pitch_count_5": 85.0,
    }


def history_features(side: str, pitcher_name: str, history: list[dict], current_date: pd.Timestamp) -> dict:
    """Build pre-game rolling starter features from prior starts."""
    features = neutral_pitcher_features(side)
    features[f"{side}_starting_pitcher"] = pitcher_name
    if not history:
        return features

    recent = history[-5:]
    innings = sum(row["innings_pitched"] for row in recent)
    earned_runs = sum(row["earned_runs"] for row in recent)
    strikeouts = sum(row["strikeouts"] for row in recent)
    walks = sum(row["walks"] for row in recent)
    hits_allowed = sum(row["hits_allowed"] for row in recent)
    home_runs_allowed = sum(row["home_runs_allowed"] for row in recent)
    pitches = [row["pitches_thrown"] for row in recent]
    features.update(
        {
            f"{side}_starter_rest_days": (current_date - history[-1]["game_date"]).days,
            f"{side}_starter_rolling_era_5": safe_rate(earned_runs * 9, innings, 4.50),
            f"{side}_starter_rolling_whip_5": safe_rate(hits_allowed + walks, innings, 1.30),
            f"{side}_starter_rolling_k_per_9_5": safe_rate(strikeouts * 9, innings, 8.0),
            f"{side}_starter_rolling_bb_per_9_5": safe_rate(walks * 9, innings, 3.0),
            f"{side}_starter_rolling_hr_per_9_5": safe_rate(home_runs_allowed * 9, innings, 1.1),
            f"{side}_starter_avg_pitch_count_5": mean(pitches, 85.0),
        }
    )
    return features


def load_games() -> pd.DataFrame:
    """Load games."""
    games = pd.read_csv(GAMES_PATH, parse_dates=["game_date"])
    return games.sort_values(["game_date", "game_pk"]).reset_index(drop=True)


def load_pitcher_logs() -> pd.DataFrame:
    """Load real pitcher logs if present."""
    if not PITCHER_LOGS_PATH.exists():
        return pd.DataFrame()

    logs = pd.read_csv(PITCHER_LOGS_PATH, parse_dates=["game_date"])
    required = {
        "game_date",
        "game_pk",
        "team",
        "pitcher_name",
        "is_starter",
        "innings_pitched",
        "earned_runs",
        "strikeouts",
        "walks",
        "hits_allowed",
        "home_runs_allowed",
        "pitches_thrown",
    }
    missing = required - set(logs.columns)
    if missing:
        raise ValueError(f"pitcher_game_logs.csv is missing columns: {sorted(missing)}")
    logs = logs[logs["is_starter"].astype(bool)].copy()
    for column in [
        "innings_pitched",
        "earned_runs",
        "strikeouts",
        "walks",
        "hits_allowed",
        "home_runs_allowed",
        "pitches_thrown",
    ]:
        logs[column] = pd.to_numeric(logs[column], errors="coerce").fillna(0)
    return logs.sort_values(["game_date", "game_pk"]).reset_index(drop=True)


def build_pitcher_features() -> pd.DataFrame:
    """Build one pitcher feature row per game."""
    games = load_games()
    logs = load_pitcher_logs()
    source_status = "real_logs" if not logs.empty else "placeholder"

    if logs.empty:
        rows = []
        for game in games.itertuples(index=False):
            row = {column: getattr(game, column) for column in ID_COLUMNS}
            row["pitcher_feature_source"] = source_status
            for side in SIDES:
                row.update(neutral_pitcher_features(side))
            rows.append(row)
        return pd.DataFrame(rows)

    logs_by_game_team = {(row.game_pk, row.team): row for row in logs.itertuples(index=False)}
    histories: dict[str, list[dict]] = defaultdict(list)
    rows = []
    for game in games.itertuples(index=False):
        row = {column: getattr(game, column) for column in ID_COLUMNS}
        row["pitcher_feature_source"] = source_status
        for side, team in [("home", game.home_team), ("away", game.away_team)]:
            log_row = logs_by_game_team.get((game.game_pk, team))
            if log_row is None:
                row.update(neutral_pitcher_features(side))
                continue
            row.update(history_features(side, log_row.pitcher_name, histories[log_row.pitcher_name], game.game_date))
        rows.append(row)

        for team in [game.home_team, game.away_team]:
            log_row = logs_by_game_team.get((game.game_pk, team))
            if log_row is None:
                continue
            histories[log_row.pitcher_name].append(
                {
                    "game_date": game.game_date,
                    "innings_pitched": float(log_row.innings_pitched),
                    "earned_runs": float(log_row.earned_runs),
                    "strikeouts": float(log_row.strikeouts),
                    "walks": float(log_row.walks),
                    "hits_allowed": float(log_row.hits_allowed),
                    "home_runs_allowed": float(log_row.home_runs_allowed),
                    "pitches_thrown": float(log_row.pitches_thrown),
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
        print("WARNING: Using neutral placeholder pitcher features. These should not be used for performance claims.")
    print(features.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
