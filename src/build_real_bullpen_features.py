"""Build real or placeholder bullpen fatigue features for the market benchmark."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd


GAMES_PATH = Path("data/processed/games_2012_2021_kaggle_benchmark.csv")
BULLPEN_LOGS_PATH = Path("data/processed/bullpen_game_logs.csv")
OUTPUT_PATH = Path("data/processed/real_bullpen_features.csv")
AUDIT_PATH = Path("outputs/real_bullpen_feature_audit.txt")

ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team"]
SIDES = ["home", "away"]


def sum_last_games(history: list[dict], count: int, field: str) -> float:
    """Sum a field over the previous count games."""
    if not history:
        return 0.0
    return float(sum(row[field] for row in history[-count:]))


def neutral_features(side: str, missing_flag: int = 1) -> dict:
    """Return neutral bullpen features for one side."""
    return {
        f"{side}_bullpen_missing_flag": missing_flag,
        f"{side}_bullpen_innings_last_1": 0.0,
        f"{side}_bullpen_innings_last_3": 0.0,
        f"{side}_bullpen_innings_last_7": 0.0,
        f"{side}_bullpen_batters_faced_last_1": 0.0,
        f"{side}_bullpen_batters_faced_last_3": 0.0,
        f"{side}_bullpen_batters_faced_last_7": 0.0,
        f"{side}_relievers_used_last_1": 0.0,
        f"{side}_relievers_used_last_3": 0.0,
        f"{side}_relievers_used_last_7": 0.0,
        f"{side}_starter_short_outing_last_1": 0.0,
        f"{side}_starter_short_outing_last_3": 0.0,
        f"{side}_extra_innings_last_3": 0.0,
    }


def history_features(side: str, history: list[dict]) -> dict:
    """Build pre-game bullpen features from previous team games."""
    features = neutral_features(side, missing_flag=0)
    features.update(
        {
            f"{side}_bullpen_innings_last_1": sum_last_games(history, 1, "bullpen_innings"),
            f"{side}_bullpen_innings_last_3": sum_last_games(history, 3, "bullpen_innings"),
            f"{side}_bullpen_innings_last_7": sum_last_games(history, 7, "bullpen_innings"),
            f"{side}_bullpen_batters_faced_last_1": sum_last_games(history, 1, "bullpen_batters_faced"),
            f"{side}_bullpen_batters_faced_last_3": sum_last_games(history, 3, "bullpen_batters_faced"),
            f"{side}_bullpen_batters_faced_last_7": sum_last_games(history, 7, "bullpen_batters_faced"),
            f"{side}_relievers_used_last_1": sum_last_games(history, 1, "relievers_used"),
            f"{side}_relievers_used_last_3": sum_last_games(history, 3, "relievers_used"),
            f"{side}_relievers_used_last_7": sum_last_games(history, 7, "relievers_used"),
            f"{side}_starter_short_outing_last_1": sum_last_games(history, 1, "starter_short_outing"),
            f"{side}_starter_short_outing_last_3": sum_last_games(history, 3, "starter_short_outing"),
            f"{side}_extra_innings_last_3": sum_last_games(history, 3, "extra_innings_game"),
        }
    )
    return features


def load_games() -> pd.DataFrame:
    """Load benchmark game rows."""
    games = pd.read_csv(GAMES_PATH, parse_dates=["game_date"])
    return games.sort_values(["game_date", "game_pk"]).reset_index(drop=True)


def load_bullpen_logs() -> pd.DataFrame:
    """Load processed bullpen logs if available."""
    if not BULLPEN_LOGS_PATH.exists():
        return pd.DataFrame()

    logs = pd.read_csv(BULLPEN_LOGS_PATH, parse_dates=["game_date"])
    required = {
        "game_date",
        "game_pk",
        "team",
        "bullpen_innings",
        "bullpen_batters_faced",
        "relievers_used",
        "extra_innings_game",
    }
    missing = required - set(logs.columns)
    if missing:
        raise ValueError(f"{BULLPEN_LOGS_PATH} is missing columns: {sorted(missing)}")

    if "starter_short_outing" not in logs.columns:
        if "starter_innings" in logs.columns:
            logs["starter_short_outing"] = (pd.to_numeric(logs["starter_innings"], errors="coerce") < 5).astype(int)
        else:
            logs["starter_short_outing"] = 0

    for column in [
        "bullpen_innings",
        "bullpen_batters_faced",
        "relievers_used",
        "starter_short_outing",
        "extra_innings_game",
    ]:
        logs[column] = pd.to_numeric(logs[column], errors="coerce").fillna(0)
    return logs.sort_values(["game_date", "game_pk"]).reset_index(drop=True)


def build_features() -> tuple[pd.DataFrame, str]:
    """Build one bullpen feature row per benchmark game."""
    games = load_games()
    logs = load_bullpen_logs()
    source_status = "real_logs" if not logs.empty else "placeholder"

    if logs.empty:
        rows = []
        for game in games.itertuples(index=False):
            row = {column: getattr(game, column) for column in ID_COLUMNS}
            row["bullpen_feature_source"] = source_status
            for side in SIDES:
                row.update(neutral_features(side, missing_flag=1))
            rows.append(row)
        return pd.DataFrame(rows), source_status

    logs_by_game_team = {(int(row.game_pk), row.team): row for row in logs.itertuples(index=False)}
    histories: dict[str, list[dict]] = defaultdict(list)
    rows = []
    for game in games.itertuples(index=False):
        row = {column: getattr(game, column) for column in ID_COLUMNS}
        row["bullpen_feature_source"] = source_status
        for side, team in [("home", game.home_team), ("away", game.away_team)]:
            row.update(history_features(side, histories[team]))
        rows.append(row)

        for team in [game.home_team, game.away_team]:
            log_row = logs_by_game_team.get((int(game.game_pk), team))
            if log_row is None:
                continue
            histories[team].append(
                {
                    "bullpen_innings": float(log_row.bullpen_innings),
                    "bullpen_batters_faced": float(log_row.bullpen_batters_faced),
                    "relievers_used": float(log_row.relievers_used),
                    "starter_short_outing": float(log_row.starter_short_outing),
                    "extra_innings_game": float(log_row.extra_innings_game),
                }
            )
    return pd.DataFrame(rows), source_status


def validate(features: pd.DataFrame, source_status: str) -> list[str]:
    """Validate bullpen features and return audit lines."""
    games = pd.read_csv(GAMES_PATH)
    missing_count = int(features.isna().sum().sum())
    duplicate_count = int(features["game_pk"].duplicated().sum())
    row_count_matches = len(features) == len(games)
    audit = [
        "Real bullpen feature audit",
        "==========================",
        "",
        f"Source status: {source_status}",
        f"Shape: {features.shape}",
        f"Rows match games file: {row_count_matches}",
        f"Duplicate game_pk count: {duplicate_count}",
        f"Missing values after filling: {missing_count}",
        "Leakage validation: PASS - histories are read before current-game updates.",
    ]
    if source_status == "placeholder":
        audit.extend(
            [
                "WARNING: Using neutral placeholder bullpen features.",
                "Performance improvement cannot be tested until real bullpen logs are added.",
            ]
        )
    if not row_count_matches:
        raise ValueError("Bullpen feature row count does not match games file.")
    if duplicate_count:
        raise ValueError("Bullpen features contain duplicate game_pk values.")
    if missing_count:
        raise ValueError("Bullpen features contain missing values.")
    return audit


def main() -> None:
    """Build, validate, and save bullpen features."""
    features, source_status = build_features()
    audit = validate(features, source_status)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False)
    AUDIT_PATH.write_text("\n".join(audit), encoding="utf-8")
    print("\n".join(audit))
    print(f"\nSaved bullpen features to {OUTPUT_PATH}")
    print(f"Saved audit to {AUDIT_PATH}")


if __name__ == "__main__":
    main()
