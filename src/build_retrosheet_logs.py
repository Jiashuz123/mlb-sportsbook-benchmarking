"""Build processed pitcher and bullpen logs from Retrosheet-style raw CSVs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PITCHING_RAW_PATH = Path("data/raw/retrosheet/pitching.csv")
GAMEINFO_RAW_PATH = Path("data/raw/retrosheet/gameinfo.csv")
GAMES_PATH = Path("data/processed/games_2012_2021_kaggle_benchmark.csv")
PITCHER_LOGS_OUTPUT_PATH = Path("data/processed/pitcher_game_logs.csv")
BULLPEN_LOGS_OUTPUT_PATH = Path("data/processed/bullpen_game_logs.csv")
AUDIT_OUTPUT_PATH = Path("outputs/retrosheet_log_build_audit.txt")

TEAM_CODE_MAP = {
    "ANA": "Los Angeles Angels",
    "LAA": "Los Angeles Angels",
    "ARI": "Arizona Diamondbacks",
    "ATL": "Atlanta Braves",
    "BAL": "Baltimore Orioles",
    "BOS": "Boston Red Sox",
    "CHA": "Chicago White Sox",
    "CHW": "Chicago White Sox",
    "CHN": "Chicago Cubs",
    "CHC": "Chicago Cubs",
    "CIN": "Cincinnati Reds",
    "CLE": "Cleveland Indians",
    "COL": "Colorado Rockies",
    "DET": "Detroit Tigers",
    "HOU": "Houston Astros",
    "KCA": "Kansas City Royals",
    "KC": "Kansas City Royals",
    "LAN": "Los Angeles Dodgers",
    "LAD": "Los Angeles Dodgers",
    "MIA": "Miami Marlins",
    "FLO": "Miami Marlins",
    "MIL": "Milwaukee Brewers",
    "MIN": "Minnesota Twins",
    "NYA": "New York Yankees",
    "NYY": "New York Yankees",
    "NYN": "New York Mets",
    "NYM": "New York Mets",
    "OAK": "Oakland Athletics",
    "PHI": "Philadelphia Phillies",
    "PIT": "Pittsburgh Pirates",
    "SDN": "San Diego Padres",
    "SD": "San Diego Padres",
    "SDP": "San Diego Padres",
    "SEA": "Seattle Mariners",
    "SFN": "San Francisco Giants",
    "SF": "San Francisco Giants",
    "SFG": "San Francisco Giants",
    "SLN": "St. Louis Cardinals",
    "STL": "St. Louis Cardinals",
    "TBA": "Tampa Bay Rays",
    "TB": "Tampa Bay Rays",
    "TEX": "Texas Rangers",
    "TOR": "Toronto Blue Jays",
    "WAS": "Washington Nationals",
}

NUMERIC_COLUMNS = [
    "p_ipouts",
    "p_bfp",
    "p_h",
    "p_hr",
    "p_er",
    "p_w",
    "p_k",
    "p_gs",
]


def parse_retrosheet_date(values: pd.Series) -> pd.Series:
    """Parse Retrosheet integer dates."""
    return pd.to_datetime(values.astype(str), format="%Y%m%d", errors="coerce")


def normalize_home_away(values: pd.Series) -> pd.Series:
    """Normalize Retrosheet vishome values."""
    return values.astype(str).str.lower().map({"h": "home", "v": "away"})


def load_benchmark_games() -> pd.DataFrame:
    """Load Kaggle benchmark games and build team-game rows."""
    games = pd.read_csv(GAMES_PATH, parse_dates=["game_date"])
    games = games.sort_values(["game_date", "game_pk"]).reset_index(drop=True)
    return games


def build_game_team_keys(games: pd.DataFrame) -> pd.DataFrame:
    """Create one team-side row per MLB game with occurrence keys for doubleheaders."""
    home = games[["game_date", "season", "game_pk", "home_team", "away_team"]].copy()
    home["team"] = home["home_team"]
    home["opponent"] = home["away_team"]
    home["home_away"] = "home"

    away = games[["game_date", "season", "game_pk", "home_team", "away_team"]].copy()
    away["team"] = away["away_team"]
    away["opponent"] = away["home_team"]
    away["home_away"] = "away"

    team_games = pd.concat([home, away], ignore_index=True)
    team_games = team_games.sort_values(
        ["game_date", "team", "opponent", "home_away", "game_pk"]
    ).reset_index(drop=True)
    team_games["team_game_occurrence"] = team_games.groupby(
        ["game_date", "team", "opponent", "home_away"]
    ).cumcount()
    return team_games[
        [
            "game_date",
            "season",
            "game_pk",
            "team",
            "opponent",
            "home_away",
            "team_game_occurrence",
        ]
    ]


def load_pitching_raw() -> pd.DataFrame:
    """Load and filter raw Retrosheet pitching rows for benchmark seasons."""
    if not PITCHING_RAW_PATH.exists():
        raise FileNotFoundError(f"Missing raw Retrosheet pitching file: {PITCHING_RAW_PATH}")

    needed_columns = [
        "gid",
        "id",
        "team",
        "p_seq",
        "stattype",
        "p_ipouts",
        "p_bfp",
        "p_h",
        "p_hr",
        "p_er",
        "p_w",
        "p_k",
        "p_gs",
        "date",
        "number",
        "vishome",
        "opp",
        "gametype",
    ]
    pitching = pd.read_csv(PITCHING_RAW_PATH, usecols=needed_columns)
    pitching = pitching[pitching["stattype"].eq("value")].copy()
    pitching["game_date"] = parse_retrosheet_date(pitching["date"])
    pitching["season"] = pitching["game_date"].dt.year
    pitching = pitching[
        pitching["season"].between(2012, 2021)
        & pitching["gametype"].eq("regular")
    ].copy()

    pitching["team"] = pitching["team"].map(TEAM_CODE_MAP)
    pitching["opponent"] = pitching["opp"].map(TEAM_CODE_MAP)
    pitching["home_away"] = normalize_home_away(pitching["vishome"])
    for column in NUMERIC_COLUMNS:
        pitching[column] = pd.to_numeric(pitching[column], errors="coerce").fillna(0)
    pitching = pitching.dropna(subset=["game_date", "team", "opponent", "home_away"])
    return pitching.sort_values(["game_date", "gid", "team", "p_seq"]).reset_index(drop=True)


def load_extra_innings() -> pd.DataFrame:
    """Load extra-inning indicators from gameinfo.csv when available."""
    if not GAMEINFO_RAW_PATH.exists():
        return pd.DataFrame(columns=["retrosheet_game_id", "extra_innings_game"])
    gameinfo = pd.read_csv(GAMEINFO_RAW_PATH, usecols=["gid", "date", "gametype", "innings"])
    gameinfo["game_date"] = parse_retrosheet_date(gameinfo["date"])
    gameinfo["season"] = gameinfo["game_date"].dt.year
    gameinfo = gameinfo[
        gameinfo["season"].between(2012, 2021)
        & gameinfo["gametype"].eq("regular")
    ].copy()
    gameinfo["innings"] = pd.to_numeric(gameinfo["innings"], errors="coerce")
    gameinfo["extra_innings_game"] = (gameinfo["innings"] > 9).fillna(False).astype(int)
    return gameinfo[["gid", "extra_innings_game"]].rename(columns={"gid": "retrosheet_game_id"})


def attach_game_pk(pitching: pd.DataFrame, team_games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach MLB game_pk using date/team/opponent/home_away plus occurrence."""
    game_lookup_source = pitching[
        ["game_date", "gid", "team", "opponent", "home_away"]
    ].drop_duplicates()
    game_lookup_source = game_lookup_source.sort_values(
        ["game_date", "team", "opponent", "home_away", "gid"]
    ).reset_index(drop=True)
    game_lookup_source["team_game_occurrence"] = game_lookup_source.groupby(
        ["game_date", "team", "opponent", "home_away"]
    ).cumcount()
    matched_team_games = game_lookup_source.merge(
        team_games,
        on=["game_date", "team", "opponent", "home_away", "team_game_occurrence"],
        how="left",
        validate="one_to_one",
    )
    matched_pitching = pitching.merge(
        matched_team_games[["gid", "team", "game_pk"]],
        on=["gid", "team"],
        how="left",
        validate="many_to_one",
    )
    return matched_pitching, matched_team_games


def build_pitcher_game_logs(pitching: pd.DataFrame) -> pd.DataFrame:
    """Build one row per pitcher appearance."""
    logs = pitching.copy()
    logs["pitcher_id"] = logs["id"]
    logs["pitcher_name"] = logs["id"]
    logs["is_starter"] = logs["p_gs"].eq(1).astype(int)
    logs["innings_pitched"] = logs["p_ipouts"] / 3
    logs = logs.rename(
        columns={
            "gid": "retrosheet_game_id",
            "p_er": "earned_runs",
            "p_k": "strikeouts",
            "p_w": "walks",
            "p_h": "hits_allowed",
            "p_hr": "home_runs_allowed",
            "p_bfp": "batters_faced",
        }
    )
    output_columns = [
        "game_date",
        "season",
        "game_pk",
        "retrosheet_game_id",
        "team",
        "opponent",
        "home_away",
        "pitcher_id",
        "pitcher_name",
        "is_starter",
        "innings_pitched",
        "earned_runs",
        "strikeouts",
        "walks",
        "hits_allowed",
        "home_runs_allowed",
        "batters_faced",
    ]
    return logs[output_columns].sort_values(
        ["game_date", "game_pk", "team", "is_starter"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)


def build_bullpen_game_logs(pitcher_logs: pd.DataFrame, extra_innings: pd.DataFrame) -> pd.DataFrame:
    """Build one row per team game with bullpen usage totals."""
    grouped = pitcher_logs.groupby(
        [
            "game_date",
            "season",
            "game_pk",
            "retrosheet_game_id",
            "team",
            "opponent",
            "home_away",
        ],
        dropna=False,
    )
    rows = []
    for keys, group in grouped:
        starters = group[group["is_starter"].eq(1)]
        relievers = group[group["is_starter"].eq(0)]
        rows.append(
            {
                "game_date": keys[0],
                "season": keys[1],
                "game_pk": keys[2],
                "retrosheet_game_id": keys[3],
                "team": keys[4],
                "opponent": keys[5],
                "home_away": keys[6],
                "starter_innings": float(starters["innings_pitched"].sum()),
                "starter_short_outing": int(float(starters["innings_pitched"].sum()) < 5),
                "bullpen_innings": float(relievers["innings_pitched"].sum()),
                "bullpen_batters_faced": float(relievers["batters_faced"].sum()),
                "relievers_used": int(len(relievers)),
                "bullpen_earned_runs": float(relievers["earned_runs"].sum()),
                "bullpen_hits_allowed": float(relievers["hits_allowed"].sum()),
                "bullpen_walks": float(relievers["walks"].sum()),
                "bullpen_strikeouts": float(relievers["strikeouts"].sum()),
            }
        )
    bullpen = pd.DataFrame(rows)
    if not extra_innings.empty:
        bullpen = bullpen.merge(extra_innings, on="retrosheet_game_id", how="left", validate="many_to_one")
        bullpen["extra_innings_game"] = bullpen["extra_innings_game"].fillna(0).astype(int)
    else:
        bullpen["extra_innings_game"] = 0
    return bullpen.sort_values(["game_date", "game_pk", "team"]).reset_index(drop=True)


def validate_outputs(
    games: pd.DataFrame,
    team_games: pd.DataFrame,
    matched_team_games: pd.DataFrame,
    pitcher_logs: pd.DataFrame,
    bullpen_logs: pd.DataFrame,
    pitching_raw: pd.DataFrame,
) -> str:
    """Build audit text for Retrosheet parsing and merge quality."""
    expected_team_game_rows = len(games) * 2
    matched_team_game_rows = int(matched_team_games["game_pk"].notna().sum())
    match_rate = matched_team_game_rows / expected_team_game_rows if expected_team_game_rows else 0
    unmatched = matched_team_games[matched_team_games["game_pk"].isna()].head(20)
    unmatched_codes = sorted(
        set(pitching_raw.loc[pitching_raw["team"].isna(), "team"].dropna())
        | set(pitching_raw.loc[pitching_raw["opponent"].isna(), "opp"].dropna())
    )
    extra_innings_note = (
        "Extra innings were parsed from gameinfo.csv."
        if GAMEINFO_RAW_PATH.exists()
        else "Extra innings unavailable; extra_innings_game set to 0."
    )
    lines = [
        "Retrosheet log build audit",
        "==========================",
        "",
        f"Raw pitching rows after 2012-2021 regular/value filter: {len(pitching_raw)}",
        f"Pitcher game log rows: {len(pitcher_logs)}",
        f"Bullpen team-game log rows: {len(bullpen_logs)}",
        "",
        "Team mapping validation:",
        f"Unmapped team/opponent codes after filtering: {unmatched_codes if unmatched_codes else 'None'}",
        "",
        "Merge validation against benchmark games:",
        f"Benchmark games: {len(games)}",
        f"Expected team-game rows: {expected_team_game_rows}",
        f"Retrosheet team-game rows matched: {matched_team_game_rows}",
        f"Match rate: {match_rate:.4f}",
        "",
        "Sample unmatched Retrosheet team-game rows:",
        unmatched[
            ["game_date", "team", "opponent", "home_away", "gid"]
        ].to_string(index=False) if not unmatched.empty else "None",
        "",
        extra_innings_note,
    ]
    if match_rate < 0.90:
        lines.append("WARNING: Retrosheet merge match rate is below 90%; improve mapping before modeling.")
    if pitcher_logs["game_pk"].isna().any():
        lines.append("WARNING: Some pitcher rows did not receive game_pk and were dropped from processed logs.")
    return "\n".join(lines)


def main() -> None:
    """Build processed Retrosheet pitcher and bullpen logs."""
    games = load_benchmark_games()
    team_games = build_game_team_keys(games)
    pitching_raw = load_pitching_raw()
    pitching_with_game_pk, matched_team_games = attach_game_pk(pitching_raw, team_games)
    pitcher_logs = build_pitcher_game_logs(pitching_with_game_pk.dropna(subset=["game_pk"]).copy())
    pitcher_logs["game_pk"] = pitcher_logs["game_pk"].astype(int)
    extra_innings = load_extra_innings()
    bullpen_logs = build_bullpen_game_logs(pitcher_logs, extra_innings)
    bullpen_logs["game_pk"] = bullpen_logs["game_pk"].astype(int)

    audit = validate_outputs(
        games,
        team_games,
        matched_team_games,
        pitcher_logs,
        bullpen_logs,
        pitching_raw,
    )

    PITCHER_LOGS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pitcher_logs.to_csv(PITCHER_LOGS_OUTPUT_PATH, index=False)
    bullpen_logs.to_csv(BULLPEN_LOGS_OUTPUT_PATH, index=False)
    AUDIT_OUTPUT_PATH.write_text(audit, encoding="utf-8")

    print(audit)
    print(f"\nSaved pitcher logs to {PITCHER_LOGS_OUTPUT_PATH}")
    print(f"Saved bullpen logs to {BULLPEN_LOGS_OUTPUT_PATH}")
    print(f"Saved audit to {AUDIT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
