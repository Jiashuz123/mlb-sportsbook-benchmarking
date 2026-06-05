"""Build platoon split features from optional player-level splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RAW_PATH = Path("data/raw/platoon/player_platoon_splits.csv")
BASE_PATH = Path("data/processed/features_market_selective.csv")
LINEUPS_PATH = Path("data/raw/lineups/lineups.csv")
OUTPUT_PATH = Path("data/processed/platoon_features.csv")
AUDIT_PATH = Path("outputs/platoon_features_audit.txt")
ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team"]


def load_base() -> pd.DataFrame:
    return pd.read_csv(BASE_PATH, parse_dates=["game_date"])[ID_COLUMNS + ["home_starter_name", "away_starter_name"]].copy()


def placeholder(base: pd.DataFrame, warning: str) -> tuple[pd.DataFrame, list[str]]:
    features = base[ID_COLUMNS].copy()
    features["platoon_feature_source"] = "placeholder"
    for column in [
        "home_lineup_woba_vs_away_pitcher_hand",
        "away_lineup_woba_vs_home_pitcher_hand",
        "home_lineup_xwoba_vs_away_pitcher_hand",
        "away_lineup_xwoba_vs_home_pitcher_hand",
        "home_k_rate_vs_pitcher_hand",
        "away_k_rate_vs_pitcher_hand",
        "home_iso_vs_pitcher_hand",
        "away_iso_vs_pitcher_hand",
        "platoon_advantage_home",
        "platoon_advantage_away",
        "platoon_advantage_diff",
    ]:
        features[column] = 0.0
    return features, [warning]


def main() -> None:
    base = load_base()
    if not RAW_PATH.exists() or not LINEUPS_PATH.exists():
        missing = []
        if not RAW_PATH.exists():
            missing.append("data/raw/platoon/player_platoon_splits.csv")
        if not LINEUPS_PATH.exists():
            missing.append("data/raw/lineups/lineups.csv")
        features, warnings = placeholder(base, f"WARNING: Missing {missing}. Using placeholder platoon features.")
    else:
        # Conservative scaffold: real platoon features require timestamp-safe lineups and starter handedness.
        features, warnings = placeholder(
            base,
            "WARNING: Platoon raw files found, but starter handedness/timestamp-safe lineup integration is not implemented. Using placeholders.",
        )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False)
    lines = ["Platoon feature audit", "=====================", "", f"Rows: {len(features)}", f"Source counts: {features['platoon_feature_source'].value_counts().to_dict()}", *warnings]
    AUDIT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved platoon features to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
