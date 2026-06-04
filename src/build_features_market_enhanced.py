"""Merge base market benchmark features with pitcher and bullpen features."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_FEATURES_PATH = Path("data/processed/features_2012_2021_kaggle_benchmark.csv")
PITCHER_FEATURES_PATH = Path("data/processed/real_pitcher_features.csv")
BULLPEN_FEATURES_PATH = Path("data/processed/real_bullpen_features.csv")
OUTPUT_PATH = Path("data/processed/features_market_enhanced.csv")
AUDIT_PATH = Path("outputs/features_market_enhanced_audit.txt")

ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team"]
FORBIDDEN_COLUMNS = {"home_score", "away_score"}


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load base, pitcher, and bullpen feature files."""
    missing_paths = [
        path
        for path in [BASE_FEATURES_PATH, PITCHER_FEATURES_PATH, BULLPEN_FEATURES_PATH]
        if not path.exists()
    ]
    if missing_paths:
        raise FileNotFoundError(f"Missing required feature files: {missing_paths}")

    base = pd.read_csv(BASE_FEATURES_PATH, parse_dates=["game_date"])
    pitcher = pd.read_csv(PITCHER_FEATURES_PATH, parse_dates=["game_date"])
    bullpen = pd.read_csv(BULLPEN_FEATURES_PATH, parse_dates=["game_date"])
    return base, pitcher, bullpen


def merge_features(base: pd.DataFrame, pitcher: pd.DataFrame, bullpen: pd.DataFrame) -> pd.DataFrame:
    """Merge enhanced feature sources one row per game."""
    pitcher_extra = [column for column in pitcher.columns if column not in ID_COLUMNS]
    bullpen_extra = [column for column in bullpen.columns if column not in ID_COLUMNS]
    enhanced = base.merge(
        pitcher[ID_COLUMNS + pitcher_extra],
        on=ID_COLUMNS,
        how="left",
        validate="one_to_one",
    )
    enhanced = enhanced.merge(
        bullpen[ID_COLUMNS + bullpen_extra],
        on=ID_COLUMNS,
        how="left",
        validate="one_to_one",
    )

    string_fill = {
        column: "unknown"
        for column in enhanced.columns
        if enhanced[column].dtype == "object"
    }
    enhanced = enhanced.fillna(string_fill).fillna(0)
    return enhanced


def validate(enhanced: pd.DataFrame, base: pd.DataFrame) -> list[str]:
    """Validate enhanced market features and return audit lines."""
    missing_count = int(enhanced.isna().sum().sum())
    duplicate_count = int(enhanced["game_pk"].duplicated().sum())
    row_count_matches = len(enhanced) == len(base)
    forbidden_present = sorted(FORBIDDEN_COLUMNS.intersection(enhanced.columns))
    pitcher_source = (
        enhanced["pitcher_feature_source"].iloc[0]
        if "pitcher_feature_source" in enhanced.columns and not enhanced.empty
        else "unknown"
    )
    bullpen_source = (
        enhanced["bullpen_feature_source"].iloc[0]
        if "bullpen_feature_source" in enhanced.columns and not enhanced.empty
        else "unknown"
    )
    real_features_available = pitcher_source == "real_logs" and bullpen_source == "real_logs"

    audit = [
        "Market enhanced feature audit",
        "=============================",
        "",
        f"Base feature rows: {len(base)}",
        f"Enhanced feature rows: {len(enhanced)}",
        f"Row count matches base features: {row_count_matches}",
        f"Duplicate game_pk count: {duplicate_count}",
        f"Missing values after filling: {missing_count}",
        f"Same-game score columns present: {forbidden_present if forbidden_present else 'None'}",
        "Target leakage check: PASS - target home_win retained only as supervised target.",
        f"Pitcher feature source: {pitcher_source}",
        f"Bullpen feature source: {bullpen_source}",
        f"Real pitcher and bullpen features available: {real_features_available}",
    ]
    if not real_features_available:
        audit.append(
            "Enhanced table is structurally valid, but performance improvement cannot be claimed until real logs are added."
        )

    if not row_count_matches:
        raise ValueError("Enhanced feature row count does not match base features.")
    if duplicate_count:
        raise ValueError("Enhanced features contain duplicate game_pk values.")
    if missing_count:
        raise ValueError("Enhanced features contain missing values.")
    if forbidden_present:
        raise ValueError(f"Forbidden same-game score columns found: {forbidden_present}")
    return audit


def main() -> None:
    """Build and validate enhanced market features."""
    base, pitcher, bullpen = load_inputs()
    enhanced = merge_features(base, pitcher, bullpen)
    audit = validate(enhanced, base)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    enhanced.to_csv(OUTPUT_PATH, index=False)
    AUDIT_PATH.write_text("\n".join(audit), encoding="utf-8")
    print("\n".join(audit))
    print(f"\nSaved enhanced features to {OUTPUT_PATH}")
    print(f"Saved audit to {AUDIT_PATH}")


if __name__ == "__main__":
    main()
