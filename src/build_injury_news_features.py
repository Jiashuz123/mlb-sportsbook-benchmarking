"""Build optional injury and news features with safe placeholder fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


INJURY_PATH = Path("data/raw/injuries/injury_reports.csv")
NEWS_PATH = Path("data/raw/news/news_events.csv")
BASE_PATH = Path("data/processed/features_market_selective.csv")
OUTPUT_PATH = Path("data/processed/injury_news_features.csv")
AUDIT_PATH = Path("outputs/injury_news_features_audit.txt")
ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team"]


def load_base() -> pd.DataFrame:
    return pd.read_csv(BASE_PATH, parse_dates=["game_date"])[ID_COLUMNS].copy()


def placeholder(base: pd.DataFrame, warning: str) -> tuple[pd.DataFrame, list[str]]:
    features = base.copy()
    features["injury_news_feature_source"] = "placeholder"
    for column in [
        "home_key_players_out",
        "away_key_players_out",
        "home_war_missing",
        "away_war_missing",
        "injury_impact_diff",
        "late_scratch_flag",
        "negative_news_count",
        "news_impact_score",
    ]:
        features[column] = 0.0
    return features, [warning]


def main() -> None:
    base = load_base()
    if not INJURY_PATH.exists() and not NEWS_PATH.exists():
        features, warnings = placeholder(base, "Injury/news files not found. Skipping injury/news features.")
    else:
        # Conservative scaffold until timestamp-safe injury/news schemas are present.
        features, warnings = placeholder(
            base,
            "Injury/news files found, but timestamp-safe aggregation is not implemented yet. Using placeholders.",
        )
        warnings.append("Rows without timestamps are unsafe for live prediction and must not become model features.")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False)
    lines = ["Injury/news feature audit", "=========================", "", f"Rows: {len(features)}", f"Source counts: {features['injury_news_feature_source'].value_counts().to_dict()}", *warnings]
    AUDIT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved injury/news features to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
