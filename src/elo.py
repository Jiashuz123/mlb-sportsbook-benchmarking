"""Simple Elo baseline for pre-game MLB win probabilities.

The model walks through completed games chronologically. For each game it
records the pre-game Elo ratings and home win probability, then updates both
teams after the result is known.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


INPUT_PATH = Path("data/processed/games.csv")
OUTPUT_PATH = Path("outputs/elo_predictions.csv")

STARTING_ELO = 1500.0
K_FACTOR = 20.0
HOME_FIELD_ADVANTAGE = 30.0


def expected_home_win_prob(
    home_elo: float,
    away_elo: float,
    home_field_advantage: float = HOME_FIELD_ADVANTAGE,
) -> float:
    """Calculate the home team's pre-game win probability."""
    elo_gap = home_elo + home_field_advantage - away_elo
    return 1 / (1 + 10 ** (-elo_gap / 400))


def update_elos(
    home_elo: float,
    away_elo: float,
    home_win: int,
    expected_home: float,
    k_factor: float = K_FACTOR,
) -> tuple[float, float]:
    """Update home and away Elo ratings after a completed game."""
    home_change = k_factor * (home_win - expected_home)
    return home_elo + home_change, away_elo - home_change


def run_elo(
    games: pd.DataFrame,
    starting_elo: float = STARTING_ELO,
    k_factor: float = K_FACTOR,
    home_field_advantage: float = HOME_FIELD_ADVANTAGE,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Generate pre-game Elo predictions and return final team ratings."""
    required_columns = {
        "game_date",
        "season",
        "game_pk",
        "home_team",
        "away_team",
        "home_win",
    }
    missing_columns = required_columns - set(games.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    games = games.copy()
    games["game_date"] = pd.to_datetime(games["game_date"], errors="raise")
    games = games.sort_values(["game_date", "game_pk"]).reset_index(drop=True)

    ratings: dict[str, float] = {}
    rows = []

    for game in games.itertuples(index=False):
        home_team = game.home_team
        away_team = game.away_team
        home_elo_pre = ratings.get(home_team, starting_elo)
        away_elo_pre = ratings.get(away_team, starting_elo)

        expected_home = expected_home_win_prob(
            home_elo_pre,
            away_elo_pre,
            home_field_advantage,
        )

        # Store the prediction before applying the game result.
        rows.append(
            {
                "game_date": game.game_date.date(),
                "season": game.season,
                "game_pk": game.game_pk,
                "home_team": home_team,
                "away_team": away_team,
                "home_win": game.home_win,
                "home_elo_pre": home_elo_pre,
                "away_elo_pre": away_elo_pre,
                "elo_diff": home_elo_pre + home_field_advantage - away_elo_pre,
                "elo_home_prob": expected_home,
            }
        )

        home_elo_post, away_elo_post = update_elos(
            home_elo_pre,
            away_elo_pre,
            int(game.home_win),
            expected_home,
            k_factor,
        )
        ratings[home_team] = home_elo_post
        ratings[away_team] = away_elo_post

    return pd.DataFrame(rows), ratings


def save_predictions(predictions: pd.DataFrame, output_path: Path = OUTPUT_PATH) -> None:
    """Save Elo predictions to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False)


def main() -> None:
    """Run the Elo baseline workflow."""
    games = pd.read_csv(INPUT_PATH)
    predictions, final_ratings = run_elo(games)
    save_predictions(predictions)

    print(f"Saved {len(predictions)} Elo predictions to {OUTPUT_PATH}")
    print("Top 10 final Elo ratings:")
    for team, rating in sorted(final_ratings.items(), key=lambda item: item[1], reverse=True)[:10]:
        print(f"{team}: {rating:.1f}")


if __name__ == "__main__":
    main()
