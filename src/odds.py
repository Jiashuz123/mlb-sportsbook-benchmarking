"""Manual odds ingestion and merge utilities for MLB market backtesting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RAW_ODDS_DIR = Path("data/raw/odds")
SAMPLE_TEMPLATE_PATH = RAW_ODDS_DIR / "sample_odds_template.csv"
REAL_ODDS_EXAMPLE_PATH = RAW_ODDS_DIR / "real_odds_example_format.csv"
MARKET_ODDS_OUTPUT_PATH = Path("data/processed/market_odds.csv")
PREDICTIONS_INPUT_PATH = Path("outputs/calibrated_predictions.csv")
PREDICTIONS_WITH_MARKET_OUTPUT_PATH = Path("outputs/predictions_with_market.csv")
AUDIT_OUTPUT_PATH = Path("outputs/odds_merge_audit.txt")

REQUIRED_ID_COLUMNS = [
    "game_date",
    "home_team",
    "away_team",
]

OPTIONAL_ODDS_COLUMNS = ["sportsbook", "timestamp", "market_type", "source"]

COLUMN_ALIASES = {
    "game_date": ["game_date", "date"],
    "home_team": ["home_team", "home"],
    "away_team": ["away_team", "away"],
    "home_moneyline": ["home_moneyline", "home_ml"],
    "away_moneyline": ["away_moneyline", "away_ml"],
    "opening_home_moneyline": [
        "opening_home_moneyline",
        "opening_home_ml",
        "open_home_moneyline",
        "open_home_ml",
    ],
    "opening_away_moneyline": [
        "opening_away_moneyline",
        "opening_away_ml",
        "open_away_moneyline",
        "open_away_ml",
    ],
    "closing_home_moneyline": [
        "closing_home_moneyline",
        "closing_home_ml",
        "close_home_moneyline",
        "close_home_ml",
    ],
    "closing_away_moneyline": [
        "closing_away_moneyline",
        "closing_away_ml",
        "close_away_moneyline",
        "close_away_ml",
    ],
}

OUTPUT_ODDS_COLUMNS = [
    "game_date",
    "home_team",
    "away_team",
    "home_moneyline",
    "away_moneyline",
    "opening_home_moneyline",
    "opening_away_moneyline",
    "closing_home_moneyline",
    "closing_away_moneyline",
    "raw_home_implied_prob",
    "raw_away_implied_prob",
    "raw_open_home_implied_prob",
    "raw_open_away_implied_prob",
    "raw_close_home_implied_prob",
    "raw_close_away_implied_prob",
    "market_home_prob",
    "market_away_prob",
    "open_market_home_prob",
    "open_market_away_prob",
    "close_market_home_prob",
    "close_market_away_prob",
    "sportsbook",
    "timestamp",
    "source",
    "is_synthetic_odds",
]

SYNTHETIC_SOURCE_MARKERS = ["synthetic", "fake", "template", "test"]
IGNORED_ODDS_FILENAMES = {SAMPLE_TEMPLATE_PATH.name, REAL_ODDS_EXAMPLE_PATH.name}

TEAM_NAME_MAP = {
    "ARI": "Arizona Diamondbacks",
    "Arizona": "Arizona Diamondbacks",
    "ATL": "Atlanta Braves",
    "Atlanta": "Atlanta Braves",
    "BAL": "Baltimore Orioles",
    "Baltimore": "Baltimore Orioles",
    "BOS": "Boston Red Sox",
    "Boston": "Boston Red Sox",
    "Boston Red Sox": "Boston Red Sox",
    "CHC": "Chicago Cubs",
    "Chi Cubs": "Chicago Cubs",
    "Chicago Cubs": "Chicago Cubs",
    "CIN": "Cincinnati Reds",
    "Cincinnati": "Cincinnati Reds",
    "CLE": "Cleveland Guardians",
    "Cleveland": "Cleveland Guardians",
    "COL": "Colorado Rockies",
    "Colorado": "Colorado Rockies",
    "CWS": "Chicago White Sox",
    "Chi White Sox": "Chicago White Sox",
    "Chicago White Sox": "Chicago White Sox",
    "DET": "Detroit Tigers",
    "Detroit": "Detroit Tigers",
    "HOU": "Houston Astros",
    "Houston": "Houston Astros",
    "KC Royals": "Kansas City Royals",
    "KCR": "Kansas City Royals",
    "Kansas City": "Kansas City Royals",
    "LAA": "Los Angeles Angels",
    "LA Angels": "Los Angeles Angels",
    "LAD": "Los Angeles Dodgers",
    "LA Dodgers": "Los Angeles Dodgers",
    "Los Angeles Dodgers": "Los Angeles Dodgers",
    "MIA": "Miami Marlins",
    "Miami": "Miami Marlins",
    "MIL": "Milwaukee Brewers",
    "Milwaukee": "Milwaukee Brewers",
    "MIN": "Minnesota Twins",
    "Minnesota": "Minnesota Twins",
    "NY Mets": "New York Mets",
    "NYM": "New York Mets",
    "NY Yankees": "New York Yankees",
    "NYY": "New York Yankees",
    "New York Yankees": "New York Yankees",
    "OAK": "Oakland Athletics",
    "Oakland": "Oakland Athletics",
    "PHI": "Philadelphia Phillies",
    "Philadelphia": "Philadelphia Phillies",
    "PIT": "Pittsburgh Pirates",
    "Pittsburgh": "Pittsburgh Pirates",
    "SD Padres": "San Diego Padres",
    "SDP": "San Diego Padres",
    "San Diego": "San Diego Padres",
    "SEA": "Seattle Mariners",
    "Seattle": "Seattle Mariners",
    "SF Giants": "San Francisco Giants",
    "SFG": "San Francisco Giants",
    "San Francisco": "San Francisco Giants",
    "STL": "St. Louis Cardinals",
    "St Louis": "St. Louis Cardinals",
    "TB Rays": "Tampa Bay Rays",
    "TBR": "Tampa Bay Rays",
    "Tampa Bay": "Tampa Bay Rays",
    "TEX": "Texas Rangers",
    "Texas": "Texas Rangers",
    "TOR": "Toronto Blue Jays",
    "Toronto": "Toronto Blue Jays",
    "WAS": "Washington Nationals",
    "WSH": "Washington Nationals",
    "Washington": "Washington Nationals",
}


def normalize_team_name(name: str) -> str:
    """Normalize common odds-feed team names to MLB Stats API names."""
    if pd.isna(name):
        return name
    cleaned = str(name).strip()
    return TEAM_NAME_MAP.get(cleaned, cleaned)


def american_to_implied_prob(odds: float) -> float:
    """Convert American moneyline odds to raw implied probability."""
    if pd.isna(odds):
        return np.nan
    odds = float(odds)
    if odds < 0:
        return -odds / (-odds + 100)
    return 100 / (odds + 100)


def no_vig_probabilities(home_odds: pd.Series, away_odds: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Convert paired American odds to raw and no-vig probabilities."""
    raw_home = home_odds.apply(american_to_implied_prob)
    raw_away = away_odds.apply(american_to_implied_prob)
    total = raw_home + raw_away
    return raw_home, raw_away, raw_home / total, raw_away / total


def contains_synthetic_marker(value: object) -> bool:
    """Return True when a value is labeled as synthetic/test data."""
    if pd.isna(value):
        return False
    value = str(value).lower()
    return any(marker in value for marker in SYNTHETIC_SOURCE_MARKERS)


def standardize_odds_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy common odds-feed aliases into the project's standard column names."""
    standardized = frame.copy()
    standardized.columns = [str(column).strip() for column in standardized.columns]
    lower_to_original = {column.lower(): column for column in standardized.columns}

    for standard_name, aliases in COLUMN_ALIASES.items():
        if standard_name in standardized.columns:
            continue
        for alias in aliases:
            original = lower_to_original.get(alias.lower())
            if original is not None:
                standardized[standard_name] = standardized[original]
                break

    return standardized


def validate_odds_schema(frame: pd.DataFrame, path: Path) -> None:
    """Validate that an odds file has IDs and at least one usable moneyline pair."""
    missing_ids = set(REQUIRED_ID_COLUMNS) - set(frame.columns)
    has_generic_moneyline = {"home_moneyline", "away_moneyline"}.issubset(frame.columns)
    has_opening_moneyline = {
        "opening_home_moneyline",
        "opening_away_moneyline",
    }.issubset(frame.columns)

    if missing_ids or not (has_generic_moneyline or has_opening_moneyline):
        missing = sorted(missing_ids)
        if not has_generic_moneyline and not has_opening_moneyline:
            missing.extend(["home/away moneyline pair or opening home/away moneyline pair"])
        raise ValueError(f"{path} is missing required odds columns: {missing}")


def create_sample_template() -> None:
    """Create a fake manual odds template that should not be ingested."""
    RAW_ODDS_DIR.mkdir(parents=True, exist_ok=True)
    if SAMPLE_TEMPLATE_PATH.exists():
        return

    sample = pd.DataFrame(
        [
            ["2024-04-01", "LA Dodgers", "SF Giants", -160, 140, "example_book", "2024-04-01T12:00:00Z", "template_fake_data"],
            ["2024-04-02", "NY Yankees", "Boston", -125, 105, "example_book", "2024-04-02T12:00:00Z", "template_fake_data"],
            ["2024-04-03", "Chi Cubs", "CWS", -110, -110, "example_book", "2024-04-03T12:00:00Z", "template_fake_data"],
            ["2024-04-04", "Seattle", "TB Rays", 115, -135, "example_book", "2024-04-04T12:00:00Z", "template_fake_data"],
            ["2024-04-05", "KC Royals", "SD Padres", 130, -150, "example_book", "2024-04-05T12:00:00Z", "template_fake_data"],
        ],
        columns=[
            "game_date",
            "home_team",
            "away_team",
            "home_moneyline",
            "away_moneyline",
            "sportsbook",
            "timestamp",
            "source",
        ],
    )
    sample.to_csv(SAMPLE_TEMPLATE_PATH, index=False)


def find_real_odds_files() -> list[Path]:
    """Find manual odds CSVs, excluding fake templates and example-format files."""
    RAW_ODDS_DIR.mkdir(parents=True, exist_ok=True)
    return [
        path
        for path in sorted(RAW_ODDS_DIR.glob("*.csv"))
        if path.name not in IGNORED_ODDS_FILENAMES
    ]


def load_manual_odds_files() -> tuple[pd.DataFrame, list[Path]]:
    """Load all real manual odds CSVs from data/raw/odds."""
    paths = find_real_odds_files()
    frames = []

    for path in paths:
        frame = standardize_odds_columns(pd.read_csv(path))
        validate_odds_schema(frame, path)
        frame["source_file"] = path.name
        frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=REQUIRED_ID_COLUMNS + OPTIONAL_ODDS_COLUMNS), paths

    return pd.concat(frames, ignore_index=True), paths


def process_odds(raw_odds: pd.DataFrame) -> pd.DataFrame:
    """Normalize teams, convert odds, remove vig, and save market probabilities."""
    odds = raw_odds.copy()
    if odds.empty:
        return pd.DataFrame(columns=OUTPUT_ODDS_COLUMNS)

    odds = standardize_odds_columns(odds)
    odds["game_date"] = pd.to_datetime(odds["game_date"], errors="coerce").dt.date
    odds["home_team"] = odds["home_team"].apply(normalize_team_name)
    odds["away_team"] = odds["away_team"].apply(normalize_team_name)
    for column in [
        "home_moneyline",
        "away_moneyline",
        "opening_home_moneyline",
        "opening_away_moneyline",
        "closing_home_moneyline",
        "closing_away_moneyline",
    ]:
        if column not in odds.columns:
            odds[column] = np.nan
        odds[column] = pd.to_numeric(odds[column], errors="coerce")

    odds["home_moneyline"] = odds["home_moneyline"].fillna(odds["opening_home_moneyline"])
    odds["away_moneyline"] = odds["away_moneyline"].fillna(odds["opening_away_moneyline"])
    odds = odds.dropna(
        subset=["game_date", "home_team", "away_team", "home_moneyline", "away_moneyline"]
    )

    (
        odds["raw_home_implied_prob"],
        odds["raw_away_implied_prob"],
        odds["market_home_prob"],
        odds["market_away_prob"],
    ) = no_vig_probabilities(odds["home_moneyline"], odds["away_moneyline"])

    open_home_odds = odds["opening_home_moneyline"].fillna(odds["home_moneyline"])
    open_away_odds = odds["opening_away_moneyline"].fillna(odds["away_moneyline"])
    has_opening = open_home_odds.notna() & open_away_odds.notna()
    (
        odds["raw_open_home_implied_prob"],
        odds["raw_open_away_implied_prob"],
        odds["open_market_home_prob"],
        odds["open_market_away_prob"],
    ) = no_vig_probabilities(open_home_odds, open_away_odds)
    odds.loc[has_opening, "market_home_prob"] = odds.loc[has_opening, "open_market_home_prob"]
    odds.loc[has_opening, "market_away_prob"] = odds.loc[has_opening, "open_market_away_prob"]

    has_closing = odds["closing_home_moneyline"].notna() & odds["closing_away_moneyline"].notna()
    (
        odds["raw_close_home_implied_prob"],
        odds["raw_close_away_implied_prob"],
        odds["close_market_home_prob"],
        odds["close_market_away_prob"],
    ) = no_vig_probabilities(
        odds["closing_home_moneyline"],
        odds["closing_away_moneyline"],
    )
    odds.loc[~has_closing, [
        "raw_close_home_implied_prob",
        "raw_close_away_implied_prob",
        "close_market_home_prob",
        "close_market_away_prob",
    ]] = np.nan

    for column in ["sportsbook", "timestamp", "source"]:
        if column not in odds.columns:
            odds[column] = ""

    if "source_file" not in odds.columns:
        odds["source_file"] = ""
    metadata_columns = [
        column
        for column in ["source", "sportsbook", "market_type", "timestamp", "source_file"]
        if column in odds.columns
    ]
    odds["is_synthetic_odds"] = False
    for column in metadata_columns:
        odds["is_synthetic_odds"] = odds["is_synthetic_odds"] | odds[column].apply(contains_synthetic_marker)

    odds = odds[OUTPUT_ODDS_COLUMNS].drop_duplicates()
    return odds.sort_values(["game_date", "home_team", "away_team"]).reset_index(drop=True)


def save_market_odds(odds: pd.DataFrame) -> None:
    """Save processed odds."""
    MARKET_ODDS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    odds.to_csv(MARKET_ODDS_OUTPUT_PATH, index=False)


def merge_odds_with_predictions() -> tuple[pd.DataFrame, str]:
    """Merge processed odds into calibrated predictions and write an audit."""
    predictions = pd.read_csv(PREDICTIONS_INPUT_PATH, parse_dates=["game_date"])
    odds = pd.read_csv(MARKET_ODDS_OUTPUT_PATH, parse_dates=["game_date"])

    predictions_merge = predictions.copy()
    odds_merge = odds.copy()
    predictions_merge["game_date"] = predictions_merge["game_date"].dt.date
    if not odds_merge.empty:
        odds_merge["game_date"] = odds_merge["game_date"].dt.date
        odds_merge["home_team"] = odds_merge["home_team"].apply(normalize_team_name)
        odds_merge["away_team"] = odds_merge["away_team"].apply(normalize_team_name)

    merge_keys = ["game_date", "home_team", "away_team"]
    market_columns = [
        "game_date",
        "home_team",
        "away_team",
        "market_home_prob",
        "market_away_prob",
        "open_market_home_prob",
        "open_market_away_prob",
        "close_market_home_prob",
        "close_market_away_prob",
        "home_moneyline",
        "away_moneyline",
        "opening_home_moneyline",
        "opening_away_moneyline",
        "closing_home_moneyline",
        "closing_away_moneyline",
        "sportsbook",
        "timestamp",
        "source",
        "is_synthetic_odds",
    ]
    for column in market_columns:
        if column not in odds_merge.columns:
            odds_merge[column] = np.nan

    merged = predictions_merge.merge(
        odds_merge[market_columns],
        on=merge_keys,
        how="left",
        validate="many_to_one",
    )
    merged["has_real_market_prob"] = merged["market_home_prob"].notna()
    if "is_synthetic_odds" not in merged.columns:
        merged["is_synthetic_odds"] = False
    merged["is_synthetic_odds"] = merged["is_synthetic_odds"].fillna(False).astype(bool)
    merged.to_csv(PREDICTIONS_WITH_MARKET_OUTPUT_PATH, index=False)

    matched_games = int(merged["has_real_market_prob"].sum())
    prediction_rows = len(predictions)
    odds_rows = len(odds)
    match_rate = matched_games / prediction_rows if prediction_rows else 0.0

    prediction_keys = predictions_merge[merge_keys].drop_duplicates()
    odds_keys = odds_merge[merge_keys].drop_duplicates() if not odds_merge.empty else pd.DataFrame(columns=merge_keys)
    unmatched_odds = odds_keys.merge(prediction_keys, on=merge_keys, how="left", indicator=True)
    unmatched_odds = unmatched_odds[unmatched_odds["_merge"] == "left_only"][merge_keys]
    odds_rows_matched = odds_rows - len(unmatched_odds)
    odds_row_match_rate = odds_rows_matched / odds_rows if odds_rows else 0.0

    match_rate_by_season = (
        merged.groupby("season")["has_real_market_prob"].mean().to_string()
        if "season" in merged.columns
        else "season column not available"
    )
    sample_unmatched_predictions = merged[
        ~merged["has_real_market_prob"]
    ][["game_date", "season", "game_pk", "home_team", "away_team"]].head(10)
    sample_unmatched_odds = unmatched_odds.head(10)

    audit_lines = [
        "Odds merge audit",
        "================",
        "",
        f"Prediction rows: {prediction_rows}",
        f"Odds rows: {odds_rows}",
        f"Matched games: {matched_games}",
        f"Prediction coverage match rate overall: {match_rate:.4f}",
        f"Odds row match rate: {odds_row_match_rate:.4f}",
        "",
        "Match rate by season:",
        match_rate_by_season,
        "",
        f"Unmatched odds rows: {len(unmatched_odds)}",
        "",
        "Sample unmatched prediction rows:",
        sample_unmatched_predictions.to_string(index=False),
        "",
        "Sample unmatched odds rows:",
        sample_unmatched_odds.to_string(index=False),
    ]
    synthetic_odds_rows = int(odds["is_synthetic_odds"].sum()) if "is_synthetic_odds" in odds.columns else 0
    if synthetic_odds_rows:
        audit_lines.extend(
            [
                "",
                f"WARNING: Processed {synthetic_odds_rows} synthetic/test odds rows.",
                "Synthetic odds are for pipeline testing only and must not be interpreted as real market data.",
            ]
        )
    if match_rate < 0.80:
        audit_lines.extend(
            [
                "",
                "WARNING: Prediction coverage is below 80%. This is expected for small merge tests, but full real-market backtests need broader odds coverage.",
            ]
        )
    if odds_rows and odds_row_match_rate < 0.80:
        audit_lines.extend(
            [
                "",
                "WARNING: Odds row match rate is below 80%. Check dates and team names before using real-market results.",
            ]
        )

    audit = "\n".join(audit_lines)
    AUDIT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUTPUT_PATH.write_text(audit, encoding="utf-8")
    return merged, audit


def main() -> None:
    """Run manual odds ingestion, processing, merge, and audit."""
    create_sample_template()
    raw_odds, paths = load_manual_odds_files()
    if not paths:
        print(
            "No real odds CSV file found in data/raw/odds. "
            "Created/kept sample_odds_template.csv and wrote empty market odds."
        )
    else:
        print("Loaded real odds files:")
        for path in paths:
            print(f"- {path}")

    market_odds = process_odds(raw_odds)
    save_market_odds(market_odds)
    _, audit = merge_odds_with_predictions()

    print(f"Saved processed market odds to {MARKET_ODDS_OUTPUT_PATH}")
    print(f"Saved predictions with market columns to {PREDICTIONS_WITH_MARKET_OUTPUT_PATH}")
    print(f"Saved odds merge audit to {AUDIT_OUTPUT_PATH}")
    print()
    print(audit)


if __name__ == "__main__":
    main()
