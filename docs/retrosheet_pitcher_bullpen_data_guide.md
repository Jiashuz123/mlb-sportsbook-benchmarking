# Retrosheet Pitcher and Bullpen Data Guide

This project needs real historical pitcher and bullpen usage data before enhanced sportsbook-benchmark claims can be tested.

## Files Needed

Preferred raw files:

| File | Purpose | Expected Columns |
| --- | --- | --- |
| `data/raw/retrosheet/pitching.csv` | Player-level pitching appearances | `game_date`, `game_pk` or stable game id, `team`, `pitcher_name`, `is_starter`, `innings_pitched`, `earned_runs`, `strikeouts`, `walks`, `hits_allowed`, `home_runs_allowed`, `pitches_thrown` |
| `data/raw/retrosheet/teamstats.csv` | Team-level game usage | `game_date`, `game_pk` or stable game id, `team`, bullpen innings/pitches, relievers used, starter innings |
| `data/raw/retrosheet/gameinfo.csv` | Game metadata | `game_date`, `game_pk` or stable game id, `home_team`, `away_team`, extra innings indicator |

Processed equivalents are also supported:

| File | Purpose | Expected Columns |
| --- | --- | --- |
| `data/processed/pitcher_game_logs.csv` | Clean starter-level logs | `game_date`, `game_pk`, `team`, `pitcher_name`, `is_starter`, `innings_pitched`, `earned_runs`, `strikeouts`, `walks`, `hits_allowed`, `home_runs_allowed`, `pitches_thrown` |
| `data/processed/bullpen_game_logs.csv` | Clean team bullpen usage logs | `game_date`, `game_pk`, `team`, `bullpen_innings`, `bullpen_pitches`, `relievers_used`, `extra_innings_game`, optional `starter_innings` and `starter_short_outing` |

## Where To Put Data

Place raw Retrosheet-style files in:

```text
data/raw/retrosheet/
```

Or place already-cleaned processed logs in:

```text
data/processed/pitcher_game_logs.csv
data/processed/bullpen_game_logs.csv
```

## Leakage-Safe Feature Rules

Pitcher and bullpen features must use only games completed before the current game. The feature builders read a team's or pitcher's history before updating that history with the current game.

They must not use:

- Same-game pitcher performance
- Same-game bullpen usage
- Future starts
- Final season statistics
- Closing sportsbook lines as model inputs

First starts, missing starters, or missing bullpen logs are filled with neutral values and marked with missing/source flags.

## Why These Features Matter

Sportsbooks already price broad team strength well. To compete with sportsbook probabilities, a model needs information that can explain small residual differences around the market number.

Starting pitcher quality, pitcher rest, recent form, bullpen fatigue, short starter outings, and extra-inning bullpen stress are plausible baseball-specific signals that may affect pre-game win probability beyond simple team rolling form and Elo.

Until real logs are added, placeholder pitcher and bullpen features are useful only for validating the pipeline. They should not be used to claim improved predictive performance or sportsbook-beating edge.

