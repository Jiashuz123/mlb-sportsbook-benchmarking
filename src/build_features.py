"""Build leakage-safe pre-game features for MLB win probability modeling."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd


GAMES_PATH = Path("data/processed/games.csv")
ELO_PATH = Path("outputs/elo_predictions.csv")
FEATURES_OUTPUT_PATH = Path("data/processed/features.csv")
AUDIT_OUTPUT_PATH = Path("outputs/feature_audit.txt")

ID_TARGET_COLUMNS = [
    "game_date",
    "season",
    "game_pk",
    "home_team",
    "away_team",
    "home_win",
]

ELO_FEATURE_COLUMNS = [
    "home_elo_pre",
    "away_elo_pre",
    "elo_diff",
    "elo_home_prob",
]

ROLLING_FEATURE_COLUMNS = [
    "home_rolling_win_pct_5",
    "away_rolling_win_pct_5",
    "home_rolling_win_pct_10",
    "away_rolling_win_pct_10",
    "home_rolling_run_diff_5",
    "away_rolling_run_diff_5",
    "home_rolling_run_diff_10",
    "away_rolling_run_diff_10",
    "home_avg_runs_scored_10",
    "away_avg_runs_scored_10",
    "home_avg_runs_allowed_10",
    "away_avg_runs_allowed_10",
]

SCHEDULE_FEATURE_COLUMNS = [
    "home_rest_days",
    "away_rest_days",
    "home_games_played_so_far",
    "away_games_played_so_far",
    "month",
    "day_of_week",
    "is_weekend",
]


def mean_last(values: list[float], window: int, default: float) -> float:
    """Return the mean of the last window values, or a default when empty."""
    if not values:
        return default
    recent_values = values[-window:]
    return sum(recent_values) / len(recent_values)


def rest_days(last_game_date: pd.Timestamp | None, current_game_date: pd.Timestamp) -> int:
    """Calculate days since a team's previous game, with 7 for first game."""
    if last_game_date is None:
        return 7
    return (current_game_date - last_game_date).days


def empty_team_state() -> dict:
    """Create a per-team season state container."""
    return {
        "wins": [],
        "run_diffs": [],
        "runs_scored": [],
        "runs_allowed": [],
        "last_game_date": None,
        "games_played": 0,
    }


def load_inputs() -> pd.DataFrame:
    """Load games and Elo predictions, then merge them one row per game."""
    games = pd.read_csv(GAMES_PATH, parse_dates=["game_date"])
    elo = pd.read_csv(ELO_PATH, parse_dates=["game_date"])

    merge_columns = ID_TARGET_COLUMNS + ELO_FEATURE_COLUMNS
    data = games.merge(
        elo[merge_columns],
        on=ID_TARGET_COLUMNS,
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(games):
        raise ValueError(
            f"Merged feature input has {len(data)} rows, but games.csv has {len(games)} rows."
        )

    return data.sort_values(["season", "game_date", "game_pk"]).reset_index(drop=True)


def pre_game_team_features(
    state: dict,
    current_game_date: pd.Timestamp,
    side: str,
) -> dict:
    """Build rolling and schedule features from a team's pre-game state."""
    return {
        f"{side}_rolling_win_pct_5": mean_last(state["wins"], 5, 0.5),
        f"{side}_rolling_win_pct_10": mean_last(state["wins"], 10, 0.5),
        f"{side}_rolling_run_diff_5": mean_last(state["run_diffs"], 5, 0.0),
        f"{side}_rolling_run_diff_10": mean_last(state["run_diffs"], 10, 0.0),
        f"{side}_avg_runs_scored_10": mean_last(state["runs_scored"], 10, 0.0),
        f"{side}_avg_runs_allowed_10": mean_last(state["runs_allowed"], 10, 0.0),
        f"{side}_rest_days": rest_days(state["last_game_date"], current_game_date),
        f"{side}_games_played_so_far": state["games_played"],
    }


def update_team_state(
    state: dict,
    game_date: pd.Timestamp,
    won: int,
    runs_scored: int,
    runs_allowed: int,
) -> None:
    """Update a team state after the current game has been processed."""
    state["wins"].append(won)
    state["run_diffs"].append(runs_scored - runs_allowed)
    state["runs_scored"].append(runs_scored)
    state["runs_allowed"].append(runs_allowed)
    state["last_game_date"] = game_date
    state["games_played"] += 1


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-safe features from chronological game results."""
    rows = []

    for season, season_games in data.groupby("season", sort=True):
        team_states = defaultdict(empty_team_state)

        for game in season_games.itertuples(index=False):
            home_state = team_states[game.home_team]
            away_state = team_states[game.away_team]

            row = {
                "game_date": game.game_date.date(),
                "season": season,
                "game_pk": game.game_pk,
                "home_team": game.home_team,
                "away_team": game.away_team,
                "home_win": game.home_win,
                "home_elo_pre": game.home_elo_pre,
                "away_elo_pre": game.away_elo_pre,
                "elo_diff": game.elo_diff,
                "elo_home_prob": game.elo_home_prob,
                "month": game.game_date.month,
                "day_of_week": game.game_date.dayofweek,
                "is_weekend": int(game.game_date.dayofweek >= 5),
            }
            row.update(pre_game_team_features(home_state, game.game_date, "home"))
            row.update(pre_game_team_features(away_state, game.game_date, "away"))
            rows.append(row)

            home_win = int(game.home_win)
            away_win = 1 - home_win
            update_team_state(
                home_state,
                game.game_date,
                home_win,
                int(game.home_score),
                int(game.away_score),
            )
            update_team_state(
                away_state,
                game.game_date,
                away_win,
                int(game.away_score),
                int(game.home_score),
            )

    feature_columns = ID_TARGET_COLUMNS + ELO_FEATURE_COLUMNS + ROLLING_FEATURE_COLUMNS + SCHEDULE_FEATURE_COLUMNS
    return pd.DataFrame(rows)[feature_columns]


def validate_features(features: pd.DataFrame, games: pd.DataFrame) -> list[str]:
    """Validate the feature dataset and return printable audit lines."""
    duplicate_game_pk_count = features["game_pk"].duplicated().sum()
    probability_columns = [
        column
        for column in features.columns
        if "prob" in column or "win_pct" in column
    ]
    probability_checks = {
        column: features[column].between(0, 1).all()
        for column in probability_columns
    }

    audit_lines = [
        "Feature audit",
        "=============",
        "",
        f"Shape: {features.shape}",
        "",
        "First 10 rows:",
        features.head(10).to_string(index=False),
        "",
        "Missing values by column:",
        features.isna().sum().to_string(),
        "",
        f"Duplicate game_pk count: {duplicate_game_pk_count}",
        f"Rows in features.csv: {len(features)}",
        f"Rows in games.csv: {len(games)}",
        f"Row count matches games.csv: {len(features) == len(games)}",
        "",
        "Feature columns:",
        "\n".join(
            column
            for column in features.columns
            if column not in ID_TARGET_COLUMNS
        ),
        "",
        f"home_win only contains 0 and 1: {set(features['home_win'].unique()).issubset({0, 1})}",
        "Probability/win percentage features between 0 and 1:",
        "\n".join(f"{column}: {is_valid}" for column, is_valid in probability_checks.items()),
    ]

    if features.isna().any().any():
        raise ValueError("features.csv contains missing values.")
    if duplicate_game_pk_count:
        raise ValueError("features.csv contains duplicate game_pk values.")
    if len(features) != len(games):
        raise ValueError("features.csv row count does not match games.csv.")
    if not set(features["home_win"].unique()).issubset({0, 1}):
        raise ValueError("home_win contains values other than 0 and 1.")
    if not all(probability_checks.values()):
        raise ValueError("At least one probability/win percentage feature is outside [0, 1].")

    return audit_lines


def save_outputs(features: pd.DataFrame, audit_lines: list[str]) -> None:
    """Save features and the validation audit."""
    FEATURES_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEATURES_OUTPUT_PATH, index=False)
    AUDIT_OUTPUT_PATH.write_text("\n".join(audit_lines), encoding="utf-8")


def main() -> None:
    """Build and validate leakage-safe pre-game features."""
    data = load_inputs()
    games = pd.read_csv(GAMES_PATH)
    features = build_features(data)
    audit_lines = validate_features(features, games)
    save_outputs(features, audit_lines)
    print("\n".join(audit_lines))
    print(f"\nSaved features to {FEATURES_OUTPUT_PATH}")
    print(f"Saved feature audit to {AUDIT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
