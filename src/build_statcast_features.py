"""Build optional Statcast quality features with safe placeholder fallback."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


RAW_DIR = Path("data/raw/statcast")
BASE_PATH = Path("data/processed/features_market_selective.csv")
OUTPUT_PATH = Path("data/processed/statcast_features.csv")
AUDIT_PATH = Path("outputs/statcast_features_audit.txt")
ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team"]


FEATURE_COLUMNS = [
    "home_starter_xwoba_allowed_rolling_5",
    "away_starter_xwoba_allowed_rolling_5",
    "home_starter_hard_hit_rate_allowed_rolling_5",
    "away_starter_hard_hit_rate_allowed_rolling_5",
    "home_starter_barrel_rate_allowed_rolling_5",
    "away_starter_barrel_rate_allowed_rolling_5",
    "home_starter_avg_fastball_velocity_last_3",
    "away_starter_avg_fastball_velocity_last_3",
    "home_starter_velocity_change",
    "away_starter_velocity_change",
    "home_team_xwoba_last_14",
    "away_team_xwoba_last_14",
    "home_team_hard_hit_rate_last_14",
    "away_team_hard_hit_rate_last_14",
    "home_team_barrel_rate_last_14",
    "away_team_barrel_rate_last_14",
]


def placeholder_features(warning: str) -> tuple[pd.DataFrame, list[str]]:
    base = pd.read_csv(BASE_PATH, parse_dates=["game_date"])[ID_COLUMNS].copy()
    base["statcast_feature_source"] = "placeholder"
    for column in FEATURE_COLUMNS:
        if "velocity" in column and "change" not in column:
            base[column] = 93.0
        else:
            base[column] = 0.0
    return base, [warning]


def main() -> None:
    files = sorted(RAW_DIR.glob("statcast_*.csv"))
    if not files:
        features, warnings = placeholder_features("Statcast files not found. Skipping Statcast features.")
    else:
        # Full leakage-safe Statcast aggregation needs pitcher/team identity mappings.
        features, warnings = placeholder_features(
            "Statcast files found, but leakage-safe aggregation is not implemented yet. Using placeholder Statcast features."
        )
        warnings.append("Hard-hit should be launch_speed >= 95. Barrel proxy should be documented when launch_speed and launch_angle are available.")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False)
    lines = ["Statcast feature audit", "======================", "", f"Rows: {len(features)}", f"Source counts: {features['statcast_feature_source'].value_counts().to_dict()}", *warnings]
    AUDIT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved Statcast features to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
