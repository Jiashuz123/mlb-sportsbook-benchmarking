"""Build optional weather and park features with safe placeholder fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


WEATHER_PATH = Path("data/raw/weather/mlb_weather.csv")
PARK_PATH = Path("data/raw/parks/park_factors.csv")
BASE_PATH = Path("data/processed/features_market_selective.csv")
OUTPUT_PATH = Path("data/processed/weather_park_features.csv")
AUDIT_PATH = Path("outputs/weather_park_features_audit.txt")
ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team"]


def load_base() -> pd.DataFrame:
    return pd.read_csv(BASE_PATH, parse_dates=["game_date"])[ID_COLUMNS].copy()


def placeholder(base: pd.DataFrame, warning: str) -> tuple[pd.DataFrame, list[str]]:
    features = base.copy()
    features["weather_park_feature_source"] = "placeholder"
    features["temperature"] = 70.0
    features["wind_speed"] = 0.0
    features["wind_out_to_center_flag"] = 0
    features["wind_in_from_center_flag"] = 0
    features["humidity"] = 50.0
    features["precipitation"] = 0.0
    features["roof_closed_flag"] = 0
    features["park_run_factor"] = 1.0
    features["park_hr_factor"] = 1.0
    features["altitude"] = 0.0
    features["weather_run_environment_score"] = 0.0
    return features, [warning]


def build_real(base: pd.DataFrame, weather: pd.DataFrame, park: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    weather = weather.copy()
    weather["game_date"] = pd.to_datetime(weather["game_date"]).dt.normalize()
    park = park.copy()
    features = base.merge(weather, on=["game_date", "home_team"], how="left")
    if {"season", "home_team"}.issubset(park.columns):
        features = features.merge(park, on=["season", "home_team"], how="left", suffixes=("", "_park"))
    features["weather_park_feature_source"] = np.where(features["temperature"].notna() | features.get("park_run_factor", pd.Series(index=features.index)).notna(), "real_weather_or_park", "placeholder")
    for column, default in [
        ("temperature", 70.0),
        ("wind_speed", 0.0),
        ("humidity", 50.0),
        ("precipitation", 0.0),
        ("park_run_factor", 1.0),
        ("park_hr_factor", 1.0),
        ("altitude", 0.0),
    ]:
        if column not in features.columns:
            features[column] = default
        features[column] = pd.to_numeric(features[column], errors="coerce").fillna(default)
    roof = features.get("roof_status", "").astype(str).str.lower() if "roof_status" in features else pd.Series("", index=features.index)
    wind_direction = features.get("wind_direction", "").astype(str).str.lower() if "wind_direction" in features else pd.Series("", index=features.index)
    features["roof_closed_flag"] = roof.str.contains("closed|dome", regex=True).astype(int)
    features["wind_out_to_center_flag"] = wind_direction.str.contains("out|to center|center").astype(int)
    features["wind_in_from_center_flag"] = wind_direction.str.contains("in|from center").astype(int)
    features["weather_run_environment_score"] = (
        (features["temperature"] - 70) / 20
        + features["wind_out_to_center_flag"] * 0.5
        - features["wind_in_from_center_flag"] * 0.5
        + (features["park_run_factor"] - 1)
    )
    keep = ID_COLUMNS + [
        "weather_park_feature_source",
        "temperature",
        "wind_speed",
        "wind_out_to_center_flag",
        "wind_in_from_center_flag",
        "humidity",
        "precipitation",
        "roof_closed_flag",
        "park_run_factor",
        "park_hr_factor",
        "altitude",
        "weather_run_environment_score",
    ]
    warnings = ["If weather is historical actual weather, it is retrospective and should not be used for live deployment unless forecast-equivalent."]
    if features["weather_park_feature_source"].eq("placeholder").any():
        warnings.append("WARNING: Some games have placeholder weather/park features.")
    return features[keep], warnings


def main() -> None:
    base = load_base()
    if not WEATHER_PATH.exists() and not PARK_PATH.exists():
        features, warnings = placeholder(base, "Weather files not found. Skipping weather/park features.")
    elif not WEATHER_PATH.exists() or not PARK_PATH.exists():
        features, warnings = placeholder(base, "Weather or park file missing. Using placeholder weather/park features.")
    else:
        features, warnings = build_real(base, pd.read_csv(WEATHER_PATH), pd.read_csv(PARK_PATH))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False)
    lines = ["Weather/park feature audit", "==========================", "", f"Rows: {len(features)}", f"Source counts: {features['weather_park_feature_source'].value_counts().to_dict()}", *warnings]
    AUDIT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved weather/park features to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
