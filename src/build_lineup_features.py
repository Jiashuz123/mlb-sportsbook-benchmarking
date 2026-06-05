"""Build lineup strength features from optional projected/confirmed lineup data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RAW_PATH = Path("data/raw/lineups/lineups.csv")
BASE_PATH = Path("data/processed/features_market_selective.csv")
OUTPUT_PATH = Path("data/processed/lineup_features.csv")
AUDIT_PATH = Path("outputs/lineup_features_audit.txt")
ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team"]


def load_base() -> pd.DataFrame:
    return pd.read_csv(BASE_PATH, parse_dates=["game_date"])[ID_COLUMNS].copy()


def placeholder(base: pd.DataFrame, warning: str) -> tuple[pd.DataFrame, list[str]]:
    features = base.copy()
    features["lineup_feature_source"] = "placeholder"
    for prefix in ["home", "away"]:
        features[f"{prefix}_projected_lineup_strength"] = 0.0
        features[f"{prefix}_confirmed_lineup_strength"] = 0.0
        features[f"{prefix}_top3_batter_strength"] = 0.0
        features[f"{prefix}_missing_regulars_count"] = 0.0
    features["lineup_strength_diff"] = 0.0
    features["confirmed_lineup_available"] = 0
    features["lineup_change_from_projection"] = 0.0
    return features, [warning]


def aggregate_team_lineups(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate player rows to one team-game row."""
    raw = raw.copy()
    raw["game_date"] = pd.to_datetime(raw["game_date"]).dt.normalize()
    raw["timestamp"] = pd.to_datetime(raw.get("timestamp"), errors="coerce")
    raw["is_timestamp_safe"] = raw["timestamp"].notna()
    raw["strength"] = pd.to_numeric(
        raw.get("player_xwoba_projection", raw.get("player_woba_projection", 0.0)),
        errors="coerce",
    ).fillna(0.0)
    raw["batting_order"] = pd.to_numeric(raw["batting_order"], errors="coerce")
    raw["regular_starter_flag"] = pd.to_numeric(raw.get("regular_starter_flag", 0), errors="coerce").fillna(0)
    raw["projected_or_confirmed"] = raw["projected_or_confirmed"].astype(str).str.lower()
    safe = raw[raw["is_timestamp_safe"]].copy()
    rows = []
    for keys, group in safe.groupby(["game_date", "team", "opponent", "home_away"]):
        projected = group[group["projected_or_confirmed"].str.contains("projected", na=False)]
        confirmed = group[group["projected_or_confirmed"].str.contains("confirmed", na=False)]
        chosen = confirmed if not confirmed.empty else projected
        top3 = chosen.sort_values("batting_order").head(3)
        rows.append(
            {
                "game_date": keys[0],
                "team": keys[1],
                "opponent": keys[2],
                "home_away": keys[3],
                "projected_lineup_strength": float(projected["strength"].sum()) if not projected.empty else 0.0,
                "confirmed_lineup_strength": float(confirmed["strength"].sum()) if not confirmed.empty else 0.0,
                "top3_batter_strength": float(top3["strength"].sum()) if not top3.empty else 0.0,
                "missing_regulars_count": float(max(0, 9 - chosen["regular_starter_flag"].sum())) if not chosen.empty else 0.0,
                "confirmed_lineup_available": int(not confirmed.empty),
                "lineup_change_from_projection": float(
                    abs(confirmed["strength"].sum() - projected["strength"].sum())
                )
                if not confirmed.empty and not projected.empty
                else 0.0,
            }
        )
    return pd.DataFrame(rows)


def build_real(base: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    team_rows = aggregate_team_lineups(raw)
    if team_rows.empty:
        return placeholder(base, "WARNING: Lineup rows lacked safe timestamps. Using placeholders.")
    home = team_rows[team_rows["home_away"].astype(str).str.lower().isin(["home", "h"])].copy()
    away = team_rows[team_rows["home_away"].astype(str).str.lower().isin(["away", "v", "visitor"])].copy()
    home = home.rename(columns={c: f"home_{c}" for c in team_rows.columns if c not in ["game_date", "team", "opponent", "home_away"]})
    away = away.rename(columns={c: f"away_{c}" for c in team_rows.columns if c not in ["game_date", "team", "opponent", "home_away"]})
    features = base.merge(home, left_on=["game_date", "home_team", "away_team"], right_on=["game_date", "team", "opponent"], how="left")
    features = features.merge(away, left_on=["game_date", "away_team", "home_team"], right_on=["game_date", "team", "opponent"], how="left", suffixes=("", "_away_merge"))
    features = features.drop(columns=[c for c in ["team", "opponent", "home_away", "team_away_merge", "opponent_away_merge", "home_away_away_merge"] if c in features.columns])
    features["lineup_feature_source"] = np.where(features["home_projected_lineup_strength"].notna() | features["away_projected_lineup_strength"].notna(), "real_lineups", "placeholder")
    for prefix in ["home", "away"]:
        for column in ["projected_lineup_strength", "confirmed_lineup_strength", "top3_batter_strength", "missing_regulars_count", "confirmed_lineup_available", "lineup_change_from_projection"]:
            full = f"{prefix}_{column}"
            if full not in features.columns:
                features[full] = 0.0
            features[full] = pd.to_numeric(features[full], errors="coerce").fillna(0.0)
    features["lineup_strength_diff"] = features["home_projected_lineup_strength"] - features["away_projected_lineup_strength"]
    features["confirmed_lineup_available"] = ((features["home_confirmed_lineup_available"] > 0) & (features["away_confirmed_lineup_available"] > 0)).astype(int)
    features["lineup_change_from_projection"] = features["home_lineup_change_from_projection"] - features["away_lineup_change_from_projection"]
    warnings = ["Lineup features use only rows with non-missing timestamps."]
    if features["lineup_feature_source"].eq("placeholder").any():
        warnings.append("WARNING: Some games have placeholder lineup features.")
    return features, warnings


def main() -> None:
    base = load_base()
    required = {"game_date", "team", "opponent", "home_away", "player_id", "player_name", "batting_order", "bats", "projected_or_confirmed", "timestamp", "regular_starter_flag"}
    if not RAW_PATH.exists():
        features, warnings = placeholder(base, "WARNING: data/raw/lineups/lineups.csv not found. Using placeholder lineup features.")
    else:
        raw = pd.read_csv(RAW_PATH)
        missing = required - set(raw.columns)
        if missing:
            features, warnings = placeholder(base, f"WARNING: lineups.csv missing columns: {sorted(missing)}")
        else:
            features, warnings = build_real(base, raw)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False)
    lines = ["Lineup feature audit", "====================", "", f"Rows: {len(features)}", f"Source counts: {features['lineup_feature_source'].value_counts().to_dict()}", *warnings]
    AUDIT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved lineup features to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
