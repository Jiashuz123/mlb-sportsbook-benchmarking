"""Optional lineup and platoon feature scaffold.

This script intentionally does not download data. Place local lineup data at
data/raw/lineups/lineups.csv before extending the feature builder.
"""

from __future__ import annotations

from pathlib import Path


LINEUPS_PATH = Path("data/raw/lineups/lineups.csv")


def main() -> None:
    """Check for local lineup files and exit safely if unavailable."""
    if not LINEUPS_PATH.exists():
        print("Lineup files not found. Skipping lineup/platoon features.")
        print("Expected optional input: data/raw/lineups/lineups.csv")
        return
    print("Lineup file found, but feature construction is still a scaffold.")
    print("Potential features:")
    print("- projected_lineup_strength")
    print("- confirmed_lineup_strength")
    print("- missing_regulars_count")
    print("- team_woba_vs_pitcher_hand")
    print("- team_k_rate_vs_pitcher_hand")
    print("- team_iso_vs_pitcher_hand")
    print("- platoon_advantage_score")


if __name__ == "__main__":
    main()
