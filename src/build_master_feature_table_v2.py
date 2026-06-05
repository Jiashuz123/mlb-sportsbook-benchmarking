"""Merge advanced feature groups into a v2 model feature table."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


BASE_PATH = Path("data/processed/features_market_selective.csv")
OUTPUT_PATH = Path("data/processed/features_model_v2.csv")
AUDIT_PATH = Path("outputs/features_model_v2_audit.txt")

ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team"]
FEATURE_GROUPS = [
    {
        "name": "odds",
        "path": Path("data/processed/odds_features.csv"),
        "source_column": "odds_feature_source",
    },
    {
        "name": "lineup",
        "path": Path("data/processed/lineup_features.csv"),
        "source_column": "lineup_feature_source",
    },
    {
        "name": "platoon",
        "path": Path("data/processed/platoon_features.csv"),
        "source_column": "platoon_feature_source",
    },
    {
        "name": "statcast",
        "path": Path("data/processed/statcast_features.csv"),
        "source_column": "statcast_feature_source",
    },
    {
        "name": "weather_park",
        "path": Path("data/processed/weather_park_features.csv"),
        "source_column": "weather_park_feature_source",
    },
    {
        "name": "injury_news",
        "path": Path("data/processed/injury_news_features.csv"),
        "source_column": "injury_news_feature_source",
    },
]
EVALUATION_ONLY_PATTERNS = ["_evaluation_only"]
TARGET_LEAKAGE_COLUMNS = {
    "home_score",
    "away_score",
    "closing_home_moneyline",
    "closing_away_moneyline",
    "close_market_home_prob",
}


def load_base() -> pd.DataFrame:
    """Load the base selective feature table."""
    return pd.read_csv(BASE_PATH, parse_dates=["game_date"])


def merge_group(base: pd.DataFrame, group: dict) -> tuple[pd.DataFrame, dict, list[str]]:
    """Merge one feature group by game_pk and return status metadata."""
    warnings = []
    path = group["path"]
    source_column = group["source_column"]
    if not path.exists():
        base[source_column] = "missing_file"
        warnings.append(f"WARNING: {path} missing; group {group['name']} marked missing_file.")
        return base, {"group": group["name"], "status": "missing_file", "source_counts": {"missing_file": len(base)}}, warnings

    features = pd.read_csv(path, parse_dates=["game_date"])
    if "game_pk" not in features.columns:
        warnings.append(f"WARNING: {path} missing game_pk; attempting date/team merge.")
        merge_keys = ["game_date", "home_team", "away_team"]
    else:
        merge_keys = ["game_pk"]

    duplicate_count = int(features.duplicated(subset=merge_keys).sum())
    if duplicate_count:
        raise ValueError(f"{path} has {duplicate_count} duplicate rows on {merge_keys}")

    drop_columns = [column for column in ID_COLUMNS if column in features.columns and column not in merge_keys]
    feature_columns = features.drop(columns=drop_columns)
    merged = base.merge(feature_columns, on=merge_keys, how="left", validate="one_to_one")
    if source_column not in merged.columns:
        merged[source_column] = "unknown"
    merged[source_column] = merged[source_column].fillna("placeholder")
    source_counts = merged[source_column].value_counts(dropna=False).to_dict()
    status = "real" if any(str(key).startswith("real") for key in source_counts) else "placeholder"
    return merged, {"group": group["name"], "status": status, "source_counts": source_counts}, warnings


def validate(features: pd.DataFrame, base_rows: int, group_statuses: list[dict], warnings: list[str]) -> list[str]:
    """Validate v2 feature table and build audit lines."""
    evaluation_only_columns = [
        column
        for column in features.columns
        if any(pattern in column for pattern in EVALUATION_ONLY_PATTERNS)
    ]
    same_game_score_columns = [column for column in features.columns if column in {"home_score", "away_score"}]
    leakage_columns = [
        column
        for column in features.columns
        if column in TARGET_LEAKAGE_COLUMNS and column not in evaluation_only_columns
    ]
    duplicate_game_pk = int(features["game_pk"].duplicated().sum())
    missing_values = int(features.isna().sum().sum())
    row_count_matches = len(features) == base_rows
    audit = [
        "Model v2 feature audit",
        "======================",
        "",
        f"Rows: {len(features)}",
        f"Base rows: {base_rows}",
        f"Row count matches base features: {row_count_matches}",
        f"Duplicate game_pk count: {duplicate_game_pk}",
        f"Missing values after filling: {missing_values}",
        f"Same-game score columns present: {same_game_score_columns or 'None'}",
        f"Target leakage columns present outside evaluation-only fields: {leakage_columns or 'None'}",
        f"Evaluation-only columns excluded from modeling: {evaluation_only_columns or 'None'}",
        "",
        "Feature group statuses:",
    ]
    for status in group_statuses:
        audit.append(f"- {status['group']}: {status['status']} {status['source_counts']}")
    audit.extend(["", "Warnings:", *(warnings or ["None"])])
    if not row_count_matches:
        raise ValueError("features_model_v2 row count does not match base features.")
    if duplicate_game_pk:
        raise ValueError("features_model_v2 contains duplicate game_pk values.")
    if missing_values:
        raise ValueError("features_model_v2 contains missing values after filling.")
    if same_game_score_columns or leakage_columns:
        raise ValueError("features_model_v2 contains leakage columns.")
    return audit


def main() -> None:
    """Merge all available feature groups and save v2 table/audit."""
    base = load_base()
    features = base.copy()
    group_statuses = []
    warnings = []
    for group in FEATURE_GROUPS:
        features, status, group_warnings = merge_group(features, group)
        group_statuses.append(status)
        warnings.extend(group_warnings)

    numeric_columns = features.select_dtypes(include=[np.number]).columns
    features[numeric_columns] = features[numeric_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    object_columns = [column for column in features.columns if column not in numeric_columns]
    features[object_columns] = features[object_columns].fillna("unknown")
    audit = validate(features, len(base), group_statuses, warnings)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False)
    AUDIT_PATH.write_text("\n".join(audit), encoding="utf-8")
    print("\n".join(audit))
    print(f"\nSaved v2 feature table to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
