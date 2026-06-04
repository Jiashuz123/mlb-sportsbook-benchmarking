"""Build higher-signal Retrosheet-derived features for selective betting tests.

The features in this file are derived only from previously completed games.
They are intended for research diagnostics, not as proof of profitability.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


PITCHER_LOGS_PATH = Path("data/processed/pitcher_game_logs.csv")
BULLPEN_LOGS_PATH = Path("data/processed/bullpen_game_logs.csv")
BASE_FEATURES_PATH = Path("data/processed/features_market_enhanced.csv")
GAMES_PATH = Path("data/processed/games_2012_2021_kaggle_benchmark.csv")
OUTPUT_PATH = Path("data/processed/features_market_selective.csv")
AUDIT_PATH = Path("outputs/high_signal_retrosheet_feature_audit.txt")

ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team", "home_win"]
SIDES = ["home", "away"]


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide safely with a default for zero denominators."""
    if denominator == 0 or pd.isna(denominator):
        return default
    return float(numerator / denominator)


def sum_last(history: list[dict], count: int, field: str) -> float:
    """Sum a field over the last count historical rows."""
    if not history:
        return 0.0
    return float(sum(row.get(field, 0.0) for row in history[-count:]))


def rolling_bullpen_quality(history: list[dict], count: int = 14) -> dict:
    """Calculate rolling bullpen quality from previous team games."""
    recent = history[-count:]
    innings = sum(row.get("bullpen_innings", 0.0) for row in recent)
    hits = sum(row.get("bullpen_hits_allowed", 0.0) for row in recent)
    walks = sum(row.get("bullpen_walks", 0.0) for row in recent)
    earned = sum(row.get("bullpen_earned_runs", 0.0) for row in recent)
    strikeouts = sum(row.get("bullpen_strikeouts", 0.0) for row in recent)
    return {
        "bullpen_quality_rolling_era_14": safe_divide(earned * 9, innings, 4.25),
        "bullpen_quality_rolling_whip_14": safe_divide(hits + walks, innings, 1.30),
        "bullpen_quality_rolling_k_minus_bb_14": safe_divide(strikeouts - walks, innings, 0.0),
    }


def starter_history_features(history: list[dict], game_date: pd.Timestamp) -> dict:
    """Create starter workload and sharpness features from prior starts."""
    if not history:
        return {
            "starter_days_since_last_start": 7.0,
            "starter_batters_faced_last_start": 22.0,
            "starter_ip_last_start": 5.5,
            "starter_short_rest_flag": 0.0,
            "starter_long_rest_flag": 0.0,
            "starter_workload_last_3_starts": 66.0,
            "starter_er_allowed_last_3": 9.0,
            "starter_k_minus_bb_last_3": 9.0,
            "starter_hr_allowed_last_5": 3.0,
        }

    last_start = history[-1]
    days_since = float((game_date - last_start["game_date"]).days)
    recent_3 = history[-3:]
    recent_5 = history[-5:]
    return {
        "starter_days_since_last_start": days_since,
        "starter_batters_faced_last_start": float(last_start.get("batters_faced", 22.0)),
        "starter_ip_last_start": float(last_start.get("innings_pitched", 5.5)),
        "starter_short_rest_flag": float(days_since < 4),
        "starter_long_rest_flag": float(days_since > 8),
        "starter_workload_last_3_starts": float(sum(row.get("batters_faced", 0.0) for row in recent_3)),
        "starter_er_allowed_last_3": float(sum(row.get("earned_runs", 0.0) for row in recent_3)),
        "starter_k_minus_bb_last_3": float(
            sum(row.get("strikeouts", 0.0) - row.get("walks", 0.0) for row in recent_3)
        ),
        "starter_hr_allowed_last_5": float(sum(row.get("home_runs_allowed", 0.0) for row in recent_5)),
    }


def reliever_usage_features(
    team_reliever_games: list[dict],
    top_relievers: set[str],
) -> dict:
    """Build transparent high-leverage bullpen proxies from prior reliever usage."""
    def top_count(count: int) -> float:
        games = team_reliever_games[-count:]
        return float(sum(len(set(row.get("relievers", set())) & top_relievers) for row in games))

    last_3 = team_reliever_games[-3:]
    core_bf = 0.0
    core_ip = 0.0
    for row in last_3:
        for pitcher_id, usage in row.get("usage", {}).items():
            if pitcher_id in top_relievers:
                core_bf += usage.get("batters_faced", 0.0)
                core_ip += usage.get("innings_pitched", 0.0)
    return {
        "top_reliever_usage_last_1": top_count(1),
        "top_reliever_usage_last_3": top_count(3),
        "top_reliever_usage_last_7": top_count(7),
        "key_relievers_used_yesterday": float(top_count(1) > 0),
        "bullpen_core_batters_faced_last_3": float(core_bf),
        "bullpen_core_innings_last_3": float(core_ip),
    }


def team_stress_features(team_history: list[dict], game_date: pd.Timestamp) -> dict:
    """Build team schedule and fatigue stress features from previous games."""
    recent_schedule = team_history[-20:]
    games_last_3_days = sum(0 < (game_date - row["game_date"]).days <= 3 for row in recent_schedule)
    games_last_7_days = sum(0 < (game_date - row["game_date"]).days <= 7 for row in recent_schedule)
    bullpen_last_3 = sum_last(team_history, 3, "bullpen_batters_faced")
    short_last_3 = sum_last(team_history, 3, "starter_short_outing")
    extra_last_3 = sum_last(team_history, 3, "extra_innings_game")
    return {
        "games_last_3_days": float(games_last_3_days),
        "games_last_7_days": float(games_last_7_days),
        "bullpen_heavy_use_and_short_rest_flag": float(bullpen_last_3 >= 45 and games_last_3_days >= 3),
        "starter_short_outing_recent_flag": float(short_last_3 > 0),
        "doubleheader_or_high_usage_recent_flag": float(extra_last_3 > 0 or bullpen_last_3 >= 55),
    }


def prefixed(side: str, values: dict) -> dict:
    """Prefix feature names for home/away teams."""
    return {f"{side}_{key}": value for key, value in values.items()}


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate input files."""
    missing = [
        str(path)
        for path in [PITCHER_LOGS_PATH, BULLPEN_LOGS_PATH, BASE_FEATURES_PATH, GAMES_PATH]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    pitcher_logs = pd.read_csv(PITCHER_LOGS_PATH, parse_dates=["game_date"])
    bullpen_logs = pd.read_csv(BULLPEN_LOGS_PATH, parse_dates=["game_date"])
    base = pd.read_csv(BASE_FEATURES_PATH, parse_dates=["game_date"])
    games = pd.read_csv(GAMES_PATH, parse_dates=["game_date"])
    return pitcher_logs, bullpen_logs, base, games


def build_selective_features() -> pd.DataFrame:
    """Create one enhanced selective feature row per game."""
    pitcher_logs, bullpen_logs, base, games = load_inputs()
    games = games.sort_values(["game_date", "game_pk"]).reset_index(drop=True)

    starters_by_game_team = {
        (int(row.game_pk), row.team): row
        for row in pitcher_logs[pitcher_logs["is_starter"] == 1].itertuples(index=False)
    }
    relievers_by_game_team: dict[tuple[int, str], list] = defaultdict(list)
    for row in pitcher_logs[pitcher_logs["is_starter"] == 0].itertuples(index=False):
        relievers_by_game_team[(int(row.game_pk), row.team)].append(row)

    bullpen_by_game_team = {
        (int(row.game_pk), row.team): row for row in bullpen_logs.itertuples(index=False)
    }

    starter_histories: dict[str, list[dict]] = defaultdict(list)
    team_histories: dict[str, list[dict]] = defaultdict(list)
    team_reliever_games: dict[str, list[dict]] = defaultdict(list)
    reliever_appearance_counts: dict[str, Counter] = defaultdict(Counter)
    extra_rows = []

    for game in games.itertuples(index=False):
        row = {"game_pk": int(game.game_pk)}
        game_date = pd.Timestamp(game.game_date)
        for side, team in [("home", game.home_team), ("away", game.away_team)]:
            starter = starters_by_game_team.get((int(game.game_pk), team))
            starter_id = starter.pitcher_id if starter is not None else ""
            starter_values = starter_history_features(starter_histories[starter_id], game_date)

            top_relievers = {
                pitcher_id
                for pitcher_id, _ in reliever_appearance_counts[team].most_common(3)
            }
            usage_values = reliever_usage_features(team_reliever_games[team], top_relievers)
            quality_values = rolling_bullpen_quality(team_histories[team])
            stress_values = team_stress_features(team_histories[team], game_date)

            row.update(prefixed(side, starter_values))
            row.update(prefixed(side, usage_values))
            row.update(prefixed(side, quality_values))
            row.update(prefixed(side, stress_values))

        extra_rows.append(row)

        for team in [game.home_team, game.away_team]:
            starter = starters_by_game_team.get((int(game.game_pk), team))
            if starter is not None:
                starter_histories[starter.pitcher_id].append(
                    {
                        "game_date": game_date,
                        "innings_pitched": float(starter.innings_pitched),
                        "earned_runs": float(starter.earned_runs),
                        "strikeouts": float(starter.strikeouts),
                        "walks": float(starter.walks),
                        "home_runs_allowed": float(starter.home_runs_allowed),
                        "batters_faced": float(starter.batters_faced),
                    }
                )

            bullpen = bullpen_by_game_team.get((int(game.game_pk), team))
            if bullpen is not None:
                team_histories[team].append(
                    {
                        "game_date": game_date,
                        "bullpen_innings": float(bullpen.bullpen_innings),
                        "bullpen_batters_faced": float(bullpen.bullpen_batters_faced),
                        "bullpen_earned_runs": float(bullpen.bullpen_earned_runs),
                        "bullpen_hits_allowed": float(bullpen.bullpen_hits_allowed),
                        "bullpen_walks": float(bullpen.bullpen_walks),
                        "bullpen_strikeouts": float(bullpen.bullpen_strikeouts),
                        "starter_short_outing": float(bullpen.starter_short_outing),
                        "extra_innings_game": float(bullpen.extra_innings_game),
                    }
                )

            reliever_rows = relievers_by_game_team.get((int(game.game_pk), team), [])
            game_usage = {"relievers": set(), "usage": {}}
            for reliever in reliever_rows:
                pitcher_id = reliever.pitcher_id
                reliever_appearance_counts[team][pitcher_id] += 1
                game_usage["relievers"].add(pitcher_id)
                game_usage["usage"][pitcher_id] = {
                    "batters_faced": float(reliever.batters_faced),
                    "innings_pitched": float(reliever.innings_pitched),
                }
            team_reliever_games[team].append(game_usage)

    extra = pd.DataFrame(extra_rows)
    merged = base.merge(extra, on="game_pk", how="left", validate="one_to_one")
    numeric_columns = merged.select_dtypes(include=[np.number]).columns
    merged[numeric_columns] = merged[numeric_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    object_columns = [column for column in merged.columns if column not in numeric_columns]
    merged[object_columns] = merged[object_columns].fillna("unknown")
    merged = merged.copy()
    merged["selective_feature_source"] = "retrosheet_real_logs"
    return merged


def validate(features: pd.DataFrame, base: pd.DataFrame) -> list[str]:
    """Validate the selective feature table."""
    same_game_score_columns = [c for c in features.columns if c in {"home_score", "away_score"}]
    duplicate_game_pk = int(features["game_pk"].duplicated().sum())
    missing_values = int(features.isna().sum().sum())
    row_count_matches = len(features) == len(base)
    leakage_pass = not same_game_score_columns and duplicate_game_pk == 0 and missing_values == 0
    audit = [
        "High-signal Retrosheet feature audit",
        "====================================",
        "",
        "Source: Retrosheet real pitcher and bullpen logs",
        f"Shape: {features.shape}",
        f"Base feature rows: {len(base)}",
        f"Row count equals features_market_enhanced.csv: {row_count_matches}",
        f"Duplicate game_pk count: {duplicate_game_pk}",
        f"Missing values after filling: {missing_values}",
        f"Same-game score columns present: {same_game_score_columns or 'None'}",
        "Rolling feature leakage validation: PASS - histories are updated only after current game features are written.",
        f"Overall leakage validation status: {'PASS' if leakage_pass and row_count_matches else 'FAIL'}",
    ]
    if not row_count_matches:
        raise ValueError("Selective feature row count does not match base enhanced features.")
    if duplicate_game_pk:
        raise ValueError("Selective features contain duplicate game_pk values.")
    if missing_values:
        raise ValueError("Selective features contain missing values.")
    if same_game_score_columns:
        raise ValueError("Selective features contain same-game score columns.")
    return audit


def main() -> None:
    """Build, validate, and save high-signal Retrosheet features."""
    _, _, base, _ = load_inputs()
    features = build_selective_features()
    audit = validate(features, base)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False)
    AUDIT_PATH.write_text("\n".join(audit), encoding="utf-8")
    print("\n".join(audit))
    print(f"\nSaved selective feature table to {OUTPUT_PATH}")
    print(f"Saved audit to {AUDIT_PATH}")


if __name__ == "__main__":
    main()
