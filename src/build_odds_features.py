"""Build advanced odds features from optional multi-book moneyline data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RAW_PATH = Path("data/raw/odds/multi_book_odds.csv")
BASE_PATH = Path("data/processed/features_market_selective.csv")
OUTPUT_PATH = Path("data/processed/odds_features.csv")
AUDIT_PATH = Path("outputs/odds_features_audit.txt")

ID_COLUMNS = ["game_date", "season", "game_pk", "home_team", "away_team"]


def american_to_implied_prob(odds: pd.Series) -> pd.Series:
    """Convert American odds to implied probability."""
    values = pd.to_numeric(odds, errors="coerce")
    return np.where(values < 0, -values / (-values + 100), 100 / (values + 100))


def american_to_decimal(odds: pd.Series) -> pd.Series:
    """Convert American odds to decimal odds."""
    values = pd.to_numeric(odds, errors="coerce")
    return np.where(values > 0, 1 + values / 100, 1 + 100 / values.abs())


def load_base() -> pd.DataFrame:
    """Load base rows that define the game universe."""
    return pd.read_csv(BASE_PATH, parse_dates=["game_date"])[ID_COLUMNS].copy()


def placeholder_features(base: pd.DataFrame, warning: str) -> tuple[pd.DataFrame, list[str]]:
    """Create neutral row-aligned odds features."""
    features = base.copy()
    features["odds_feature_source"] = "placeholder"
    features["consensus_home_prob"] = 0.5
    features["best_home_moneyline"] = 100.0
    features["best_away_moneyline"] = 100.0
    features["best_home_breakeven_prob"] = 0.5
    features["best_away_breakeven_prob"] = 0.5
    features["book_disagreement_prob_std"] = 0.0
    features["book_disagreement_prob_range"] = 0.0
    features["num_books_available"] = 0
    features["favorite_flip_flag"] = 0
    features["line_movement_home_prob"] = 0.0
    features["open_market_home_prob"] = 0.5
    features["close_market_home_prob_evaluation_only"] = np.nan
    return features, [warning]


def normalize_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize dates and numeric odds columns."""
    raw = raw.copy()
    raw["game_date"] = pd.to_datetime(raw["game_date"]).dt.normalize()
    for column in [
        "home_moneyline",
        "away_moneyline",
        "opening_home_moneyline",
        "opening_away_moneyline",
        "closing_home_moneyline",
        "closing_away_moneyline",
    ]:
        if column in raw.columns:
            raw[column] = pd.to_numeric(raw[column], errors="coerce")
    if "timestamp" in raw.columns:
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
    return raw


def build_real_features(base: pd.DataFrame, raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build one odds feature row per base game."""
    raw = normalize_raw(raw)
    raw["home_prob"] = american_to_implied_prob(raw["home_moneyline"])
    raw["away_prob"] = american_to_implied_prob(raw["away_moneyline"])
    raw["home_no_vig_prob"] = raw["home_prob"] / (raw["home_prob"] + raw["away_prob"])
    if {"opening_home_moneyline", "opening_away_moneyline"}.issubset(raw.columns):
        raw["open_home_raw"] = american_to_implied_prob(raw["opening_home_moneyline"])
        raw["open_away_raw"] = american_to_implied_prob(raw["opening_away_moneyline"])
        raw["open_market_home_prob"] = raw["open_home_raw"] / (raw["open_home_raw"] + raw["open_away_raw"])
    else:
        raw["open_market_home_prob"] = raw["home_no_vig_prob"]
    if {"closing_home_moneyline", "closing_away_moneyline"}.issubset(raw.columns):
        raw["close_home_raw"] = american_to_implied_prob(raw["closing_home_moneyline"])
        raw["close_away_raw"] = american_to_implied_prob(raw["closing_away_moneyline"])
        raw["close_market_home_prob_evaluation_only"] = raw["close_home_raw"] / (
            raw["close_home_raw"] + raw["close_away_raw"]
        )
    else:
        raw["close_market_home_prob_evaluation_only"] = np.nan

    group_keys = ["game_date", "home_team", "away_team"]
    rows = []
    for keys, group in raw.groupby(group_keys):
        home_probs = group["home_no_vig_prob"].dropna()
        best_home = group["home_moneyline"].max()
        best_away = group["away_moneyline"].max()
        opening = group["open_market_home_prob"].dropna()
        closing = group["close_market_home_prob_evaluation_only"].dropna()
        timestamped = group.dropna(subset=["timestamp"]).sort_values("timestamp") if "timestamp" in group else pd.DataFrame()
        line_movement = 0.0
        if not timestamped.empty and len(timestamped) >= 2:
            line_movement = float(timestamped["home_no_vig_prob"].iloc[-1] - timestamped["home_no_vig_prob"].iloc[0])
        rows.append(
            {
                "game_date": keys[0],
                "home_team": keys[1],
                "away_team": keys[2],
                "odds_feature_source": "real_multi_book",
                "consensus_home_prob": float(home_probs.mean()) if not home_probs.empty else 0.5,
                "best_home_moneyline": float(best_home) if not pd.isna(best_home) else 100.0,
                "best_away_moneyline": float(best_away) if not pd.isna(best_away) else 100.0,
                "book_disagreement_prob_std": float(home_probs.std(ddof=0)) if len(home_probs) else 0.0,
                "book_disagreement_prob_range": float(home_probs.max() - home_probs.min()) if len(home_probs) else 0.0,
                "num_books_available": int(group["sportsbook"].nunique()) if "sportsbook" in group else len(group),
                "favorite_flip_flag": int((group["home_moneyline"] < group["away_moneyline"]).nunique() > 1),
                "line_movement_home_prob": line_movement,
                "open_market_home_prob": float(opening.mean()) if not opening.empty else 0.5,
                "close_market_home_prob_evaluation_only": float(closing.mean()) if not closing.empty else np.nan,
            }
        )
    built = pd.DataFrame(rows)
    features = base.merge(built, on=["game_date", "home_team", "away_team"], how="left")
    features["odds_feature_source"] = features["odds_feature_source"].fillna("placeholder")
    for column in ["best_home_moneyline", "best_away_moneyline"]:
        features[column] = features[column].fillna(100.0)
    features["best_home_breakeven_prob"] = 1 / american_to_decimal(features["best_home_moneyline"])
    features["best_away_breakeven_prob"] = 1 / american_to_decimal(features["best_away_moneyline"])
    numeric = features.select_dtypes(include=[np.number]).columns
    features[numeric] = features[numeric].replace([np.inf, -np.inf], np.nan)
    fill_values = {
        "consensus_home_prob": 0.5,
        "book_disagreement_prob_std": 0.0,
        "book_disagreement_prob_range": 0.0,
        "num_books_available": 0,
        "favorite_flip_flag": 0,
        "line_movement_home_prob": 0.0,
        "open_market_home_prob": 0.5,
        "best_home_breakeven_prob": 0.5,
        "best_away_breakeven_prob": 0.5,
    }
    features = features.fillna(fill_values)
    warnings = []
    if features["odds_feature_source"].eq("placeholder").any():
        warnings.append("WARNING: Some games have placeholder odds features because no multi-book row matched.")
    warnings.append("Closing odds are stored only as close_market_home_prob_evaluation_only and must be excluded from model features.")
    return features, warnings


def main() -> None:
    """Build odds features and save audit."""
    base = load_base()
    if not RAW_PATH.exists():
        features, warnings = placeholder_features(
            base,
            "WARNING: data/raw/odds/multi_book_odds.csv not found. Using placeholder odds features.",
        )
    else:
        raw = pd.read_csv(RAW_PATH)
        required = {"game_date", "home_team", "away_team", "sportsbook", "timestamp", "home_moneyline", "away_moneyline", "market_type"}
        missing = required - set(raw.columns)
        if missing:
            features, warnings = placeholder_features(base, f"WARNING: multi_book_odds.csv missing columns: {sorted(missing)}")
        else:
            features, warnings = build_real_features(base, raw)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUTPUT_PATH, index=False)
    lines = [
        "Odds feature audit",
        "==================",
        "",
        f"Rows: {len(features)}",
        f"Source counts: {features['odds_feature_source'].value_counts().to_dict()}",
        "Evaluation-only columns: ['close_market_home_prob_evaluation_only']",
        *warnings,
    ]
    AUDIT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved odds features to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
