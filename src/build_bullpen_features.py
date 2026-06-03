"""Build leakage-safe bullpen features and enhanced model table.

The current project does not yet include real bullpen usage logs. If
`data/processed/bullpen_game_logs.csv` is unavailable, this script creates
neutral bullpen placeholders and still writes `data/processed/features_enhanced.csv`.

Expected optional bullpen log columns:
- game_date
- game_pk
- team
- bullpen_innings
- bullpen_pitch_count
- closer_used
- extra_innings
- starter_innings
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd

from build_pitcher_features import build_pitcher_features, save_pitcher_features


GAMES_PATH = Path("data/processed/games.csv")
BASE_FEATURES_PATH = Path("data/processed/features.csv")
BULLPEN_LOGS_PATH = Path("data/processed/bullpen_game_logs.csv")
BULLPEN_FEATURES_OUTPUT_PATH = Path("data/processed/bullpen_features.csv")
PITCHER_FEATURES_OUTPUT_PATH = Path("data/processed/pitcher_features.csv")
ENHANCED_FEATURES_OUTPUT_PATH = Path("data/processed/features_enhanced.csv")
AUDIT_OUTPUT_PATH = Path("outputs/enhanced_feature_audit.txt")

ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team"]
SIDES = ["home", "away"]
FORBIDDEN_MODEL_COLUMNS = {"home_score", "away_score"}


def sum_recent(history: list[dict], days: int, current_date: pd.Timestamp, field: str) -> float:
    """Sum one usage field over games before current_date within a day window."""
    total = 0.0
    for row in history:
        age = (current_date - row["game_date"]).days
        if 0 < age <= days:
            total += row[field]
    return total


def previous_game_flag(history: list[dict], current_date: pd.Timestamp, field: str) -> int:
    """Return a flag from the previous day's game only."""
    for row in reversed(history):
        age = (current_date - row["game_date"]).days
        if age == 1:
            return int(row[field])
        if age > 1:
            return 0
    return 0


def neutral_bullpen_features(side: str) -> dict:
    """Return neutral bullpen features when no prior usage data is available."""
    return {
        f"{side}_bullpen_innings_last_1_day": 0.0,
        f"{side}_bullpen_innings_last_3_days": 0.0,
        f"{side}_bullpen_innings_last_7_days": 0.0,
        f"{side}_bullpen_pitch_count_last_1_day": 0.0,
        f"{side}_bullpen_pitch_count_last_3_days": 0.0,
        f"{side}_closer_used_yesterday": 0,
        f"{side}_extra_innings_previous_game": 0,
        f"{side}_starter_fewer_than_5_innings_yesterday": 0,
    }


def bullpen_history_features(side: str, history: list[dict], current_date: pd.Timestamp) -> dict:
    """Build pre-game bullpen features from prior team games."""
    return {
        f"{side}_bullpen_innings_last_1_day": sum_recent(history, 1, current_date, "bullpen_innings"),
        f"{side}_bullpen_innings_last_3_days": sum_recent(history, 3, current_date, "bullpen_innings"),
        f"{side}_bullpen_innings_last_7_days": sum_recent(history, 7, current_date, "bullpen_innings"),
        f"{side}_bullpen_pitch_count_last_1_day": sum_recent(history, 1, current_date, "bullpen_pitch_count"),
        f"{side}_bullpen_pitch_count_last_3_days": sum_recent(history, 3, current_date, "bullpen_pitch_count"),
        f"{side}_closer_used_yesterday": previous_game_flag(history, current_date, "closer_used"),
        f"{side}_extra_innings_previous_game": previous_game_flag(history, current_date, "extra_innings"),
        f"{side}_starter_fewer_than_5_innings_yesterday": previous_game_flag(
            history,
            current_date,
            "starter_fewer_than_5_innings",
        ),
    }


def load_games() -> pd.DataFrame:
    """Load game identifiers."""
    games = pd.read_csv(GAMES_PATH, parse_dates=["game_date"])
    return games.sort_values(["game_date", "game_pk"]).reset_index(drop=True)


def load_bullpen_logs() -> pd.DataFrame:
    """Load optional bullpen game logs."""
    if not BULLPEN_LOGS_PATH.exists():
        return pd.DataFrame()

    logs = pd.read_csv(BULLPEN_LOGS_PATH, parse_dates=["game_date"])
    required = {
        "game_date",
        "game_pk",
        "team",
        "bullpen_innings",
        "bullpen_pitch_count",
        "closer_used",
        "extra_innings",
        "starter_innings",
    }
    missing = required - set(logs.columns)
    if missing:
        raise ValueError(f"bullpen_game_logs.csv is missing columns: {sorted(missing)}")

    numeric_columns = [
        "bullpen_innings",
        "bullpen_pitch_count",
        "closer_used",
        "extra_innings",
        "starter_innings",
    ]
    for column in numeric_columns:
        logs[column] = pd.to_numeric(logs[column], errors="coerce").fillna(0)
    logs["starter_fewer_than_5_innings"] = (logs["starter_innings"] < 5).astype(int)
    return logs.sort_values(["game_date", "game_pk"]).reset_index(drop=True)


def build_bullpen_features() -> pd.DataFrame:
    """Build bullpen features one row per game."""
    games = load_games()
    logs = load_bullpen_logs()

    if logs.empty:
        rows = []
        for game in games.itertuples(index=False):
            row = {column: getattr(game, column) for column in ID_COLUMNS}
            for side in SIDES:
                row.update(neutral_bullpen_features(side))
            rows.append(row)
        return pd.DataFrame(rows)

    logs_by_game_team = {
        (row.game_pk, row.team): row
        for row in logs.itertuples(index=False)
    }
    team_histories: dict[str, list[dict]] = defaultdict(list)
    rows = []

    for game in games.itertuples(index=False):
        row = {column: getattr(game, column) for column in ID_COLUMNS}
        for side, team in [("home", game.home_team), ("away", game.away_team)]:
            row.update(bullpen_history_features(side, team_histories[team], game.game_date))
        rows.append(row)

        for team in [game.home_team, game.away_team]:
            log_row = logs_by_game_team.get((game.game_pk, team))
            if log_row is None:
                continue
            team_histories[team].append(
                {
                    "game_date": game.game_date,
                    "bullpen_innings": float(log_row.bullpen_innings),
                    "bullpen_pitch_count": float(log_row.bullpen_pitch_count),
                    "closer_used": int(log_row.closer_used),
                    "extra_innings": int(log_row.extra_innings),
                    "starter_fewer_than_5_innings": int(log_row.starter_fewer_than_5_innings),
                }
            )

    return pd.DataFrame(rows)


def merge_enhanced_features(pitcher_features: pd.DataFrame, bullpen_features: pd.DataFrame) -> pd.DataFrame:
    """Merge base, pitcher, and bullpen features."""
    base = pd.read_csv(BASE_FEATURES_PATH, parse_dates=["game_date"])
    pitcher = pitcher_features.copy()
    bullpen = bullpen_features.copy()
    pitcher["game_date"] = pd.to_datetime(pitcher["game_date"])
    bullpen["game_date"] = pd.to_datetime(bullpen["game_date"])

    enhanced = base.merge(pitcher, on=ID_COLUMNS, how="left", validate="one_to_one")
    enhanced = enhanced.merge(bullpen, on=ID_COLUMNS, how="left", validate="one_to_one")

    enhanced = enhanced.fillna(
        {
            column: "unknown"
            for column in enhanced.columns
            if column.endswith("_starting_pitcher") or column.endswith("_pitcher_hand")
        }
    )
    enhanced = enhanced.fillna(0)
    return enhanced


def validate_enhanced_features(enhanced: pd.DataFrame) -> list[str]:
    """Validate enhanced feature table and return audit lines."""
    games = pd.read_csv(GAMES_PATH)
    missing_count = int(enhanced.isna().sum().sum())
    forbidden_present = sorted(FORBIDDEN_MODEL_COLUMNS.intersection(enhanced.columns))
    duplicate_game_pk_count = int(enhanced["game_pk"].duplicated().sum())
    row_count_matches = len(enhanced) == len(games)

    audit_lines = [
        "Enhanced feature audit",
        "======================",
        "",
        f"features_enhanced shape: {enhanced.shape}",
        f"games.csv rows: {len(games)}",
        f"Row count matches games.csv: {row_count_matches}",
        f"Missing values after filling: {missing_count}",
        f"Duplicate game_pk count: {duplicate_game_pk_count}",
        f"Same-game score columns present: {forbidden_present if forbidden_present else 'None'}",
        f"Pitcher logs available: {PITCHER_FEATURES_OUTPUT_PATH.exists()}",
        f"Bullpen logs available: {BULLPEN_LOGS_PATH.exists()}",
        "",
        "Leakage note: rolling pitcher and bullpen features are read before updating histories with the current game.",
        "If real pitcher/bullpen logs are absent, neutral placeholder values are used and should not be expected to improve the model.",
    ]

    if not row_count_matches:
        raise ValueError("features_enhanced.csv row count does not match games.csv.")
    if missing_count:
        raise ValueError("features_enhanced.csv contains missing values.")
    if duplicate_game_pk_count:
        raise ValueError("features_enhanced.csv contains duplicate game_pk values.")
    if forbidden_present:
        raise ValueError(f"Same-game score columns found in enhanced features: {forbidden_present}")

    return audit_lines


def save_outputs(pitcher_features: pd.DataFrame, bullpen_features: pd.DataFrame, enhanced: pd.DataFrame, audit_lines: list[str]) -> None:
    """Save bullpen, enhanced, and audit outputs."""
    BULLPEN_FEATURES_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bullpen_features.to_csv(BULLPEN_FEATURES_OUTPUT_PATH, index=False)
    enhanced.to_csv(ENHANCED_FEATURES_OUTPUT_PATH, index=False)
    AUDIT_OUTPUT_PATH.write_text("\n".join(audit_lines), encoding="utf-8")


def main() -> None:
    """Build pitcher, bullpen, and enhanced features."""
    pitcher_features = build_pitcher_features()
    save_pitcher_features(pitcher_features)
    bullpen_features = build_bullpen_features()
    enhanced = merge_enhanced_features(pitcher_features, bullpen_features)
    audit_lines = validate_enhanced_features(enhanced)
    save_outputs(pitcher_features, bullpen_features, enhanced, audit_lines)

    if not BULLPEN_LOGS_PATH.exists():
        print("WARNING: bullpen_game_logs.csv not found; neutral bullpen placeholders were used.")
    print("\n".join(audit_lines))
    print(f"Saved bullpen features to {BULLPEN_FEATURES_OUTPUT_PATH}")
    print(f"Saved enhanced features to {ENHANCED_FEATURES_OUTPUT_PATH}")
    print(f"Saved audit to {AUDIT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
