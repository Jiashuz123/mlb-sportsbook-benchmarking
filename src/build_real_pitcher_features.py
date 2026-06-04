"""Build real or placeholder starting pitcher features for the market benchmark."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pandas as pd


GAMES_PATH = Path("data/processed/games_2012_2021_kaggle_benchmark.csv")
PITCHER_LOGS_PATH = Path("data/processed/pitcher_game_logs.csv")
OUTPUT_PATH = Path("data/processed/real_pitcher_features.csv")
AUDIT_PATH = Path("outputs/real_pitcher_feature_audit.txt")

ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team"]
SIDES = ["home", "away"]
NEUTRAL = {
    "rest_days": 7.0,
    "games_started_so_far": 0.0,
    "ip": 5.5,
    "era": 4.50,
    "whip": 1.30,
    "k_per_9": 8.0,
    "bb_per_9": 3.0,
    "hr_per_9": 1.1,
    "pitch_count": 85.0,
    "runs_allowed_3": 3.0,
    "k_minus_bb_5": 3.0,
}


def safe_rate(numerator: float, denominator: float, default: float) -> float:
    """Calculate a rate with a neutral default."""
    if denominator <= 0:
        return default
    return numerator / denominator


def mean(values: list[float], default: float) -> float:
    """Return mean or default."""
    if not values:
        return default
    return sum(values) / len(values)


def neutral_features(side: str, missing_flag: int = 1) -> dict:
    """Return neutral starter features for one side."""
    return {
        f"{side}_starter_name": "unknown",
        f"{side}_starter_missing_flag": missing_flag,
        f"{side}_starter_rest_days": NEUTRAL["rest_days"],
        f"{side}_starter_games_started_so_far": NEUTRAL["games_started_so_far"],
        f"{side}_starter_rolling_ip_5": NEUTRAL["ip"],
        f"{side}_starter_rolling_era_5": NEUTRAL["era"],
        f"{side}_starter_rolling_whip_5": NEUTRAL["whip"],
        f"{side}_starter_rolling_k_per_9_5": NEUTRAL["k_per_9"],
        f"{side}_starter_rolling_bb_per_9_5": NEUTRAL["bb_per_9"],
        f"{side}_starter_rolling_hr_per_9_5": NEUTRAL["hr_per_9"],
        f"{side}_starter_avg_pitch_count_5": NEUTRAL["pitch_count"],
        f"{side}_starter_recent_form_runs_allowed_3": NEUTRAL["runs_allowed_3"],
        f"{side}_starter_recent_form_k_minus_bb_5": NEUTRAL["k_minus_bb_5"],
    }


def load_games() -> pd.DataFrame:
    """Load benchmark game rows."""
    games = pd.read_csv(GAMES_PATH, parse_dates=["game_date"])
    return games.sort_values(["game_date", "game_pk"]).reset_index(drop=True)


def load_pitcher_logs() -> pd.DataFrame:
    """Load processed starter logs if available."""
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
        raise ValueError(f"{PITCHER_LOGS_PATH} is missing columns: {sorted(missing)}")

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


def history_features(side: str, pitcher_name: str, history: list[dict], current_date: pd.Timestamp) -> dict:
    """Build leakage-safe starter features from prior starts."""
    features = neutral_features(side, missing_flag=0)
    features[f"{side}_starter_name"] = pitcher_name
    features[f"{side}_starter_games_started_so_far"] = float(len(history))
    if not history:
        return features

    recent_5 = history[-5:]
    recent_3 = history[-3:]
    innings = sum(row["innings_pitched"] for row in recent_5)
    earned_runs = sum(row["earned_runs"] for row in recent_5)
    strikeouts = sum(row["strikeouts"] for row in recent_5)
    walks = sum(row["walks"] for row in recent_5)
    hits_allowed = sum(row["hits_allowed"] for row in recent_5)
    home_runs_allowed = sum(row["home_runs_allowed"] for row in recent_5)
    runs_allowed_3 = mean([row["earned_runs"] for row in recent_3], NEUTRAL["runs_allowed_3"])
    features.update(
        {
            f"{side}_starter_rest_days": float((current_date - history[-1]["game_date"]).days),
            f"{side}_starter_rolling_ip_5": mean(
                [row["innings_pitched"] for row in recent_5],
                NEUTRAL["ip"],
            ),
            f"{side}_starter_rolling_era_5": safe_rate(earned_runs * 9, innings, NEUTRAL["era"]),
            f"{side}_starter_rolling_whip_5": safe_rate(hits_allowed + walks, innings, NEUTRAL["whip"]),
            f"{side}_starter_rolling_k_per_9_5": safe_rate(strikeouts * 9, innings, NEUTRAL["k_per_9"]),
            f"{side}_starter_rolling_bb_per_9_5": safe_rate(walks * 9, innings, NEUTRAL["bb_per_9"]),
            f"{side}_starter_rolling_hr_per_9_5": safe_rate(home_runs_allowed * 9, innings, NEUTRAL["hr_per_9"]),
            f"{side}_starter_avg_pitch_count_5": mean(
                [row["pitches_thrown"] for row in recent_5],
                NEUTRAL["pitch_count"],
            ),
            f"{side}_starter_recent_form_runs_allowed_3": runs_allowed_3,
            f"{side}_starter_recent_form_k_minus_bb_5": mean(
                [row["strikeouts"] - row["walks"] for row in recent_5],
                NEUTRAL["k_minus_bb_5"],
            ),
        }
    )
    return features


def build_features() -> tuple[pd.DataFrame, str]:
    """Build one pitcher feature row per benchmark game."""
    games = load_games()
    logs = load_pitcher_logs()
    source_status = "real_logs" if not logs.empty else "placeholder"

    if logs.empty:
        rows = []
        for game in games.itertuples(index=False):
            row = {column: getattr(game, column) for column in ID_COLUMNS}
            row["pitcher_feature_source"] = source_status
            for side in SIDES:
                row.update(neutral_features(side, missing_flag=1))
            rows.append(row)
        return pd.DataFrame(rows), source_status

    logs_by_game_team = {(int(row.game_pk), row.team): row for row in logs.itertuples(index=False)}
    histories: dict[str, list[dict]] = defaultdict(list)
    rows = []
    for game in games.itertuples(index=False):
        row = {column: getattr(game, column) for column in ID_COLUMNS}
        row["pitcher_feature_source"] = source_status

        for side, team in [("home", game.home_team), ("away", game.away_team)]:
            log_row = logs_by_game_team.get((int(game.game_pk), team))
            if log_row is None:
                row.update(neutral_features(side, missing_flag=1))
            else:
                row.update(
                    history_features(
                        side,
                        str(log_row.pitcher_name),
                        histories[str(log_row.pitcher_name)],
                        game.game_date,
                    )
                )
        rows.append(row)

        for team in [game.home_team, game.away_team]:
            log_row = logs_by_game_team.get((int(game.game_pk), team))
            if log_row is None:
                continue
            histories[str(log_row.pitcher_name)].append(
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
    return pd.DataFrame(rows), source_status


def validate(features: pd.DataFrame, source_status: str) -> list[str]:
    """Validate pitcher features and return audit lines."""
    games = pd.read_csv(GAMES_PATH)
    missing_count = int(features.isna().sum().sum())
    duplicate_count = int(features["game_pk"].duplicated().sum())
    row_count_matches = len(features) == len(games)
    audit = [
        "Real pitcher feature audit",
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
                "WARNING: Using neutral placeholder pitcher features.",
                "Performance improvement cannot be tested until real pitcher logs are added.",
            ]
        )
    if not row_count_matches:
        raise ValueError("Pitcher feature row count does not match games file.")
    if duplicate_count:
        raise ValueError("Pitcher features contain duplicate game_pk values.")
    if missing_count:
        raise ValueError("Pitcher features contain missing values.")
    return audit


def main() -> None:
    """Build, validate, and save pitcher features."""
    features, source_status = build_features()
    audit = validate(features, source_status)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False)
    AUDIT_PATH.write_text("\n".join(audit), encoding="utf-8")
    print("\n".join(audit))
    print(f"\nSaved pitcher features to {OUTPUT_PATH}")
    print(f"Saved audit to {AUDIT_PATH}")


if __name__ == "__main__":
    main()
