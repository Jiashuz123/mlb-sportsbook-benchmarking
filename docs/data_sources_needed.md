# Data Sources Needed

| Data source | Purpose | Required columns | Current status | Priority |
|---|---|---|---|---|
| Sportsbook opening/closing moneylines | Benchmark model probabilities against real market prices and evaluate closing line value | `game_date`, `home_team`, `away_team`, `opening_home_moneyline`, `opening_away_moneyline`, `closing_home_moneyline`, `closing_away_moneyline`, `sportsbook`, `timestamp`, `source` | Framework exists; real historical odds not added | 1 |
| Starting pitchers | Add pre-game starter identity and rest context | `game_date`, `game_pk`, `team`, `pitcher_name`, `is_starter` | Placeholder feature framework exists; real logs not added | 2 |
| Pitcher game logs | Build rolling starter skill and workload features | `game_date`, `game_pk`, `team`, `pitcher_name`, `is_starter`, `innings_pitched`, `earned_runs`, `strikeouts`, `walks`, `hits_allowed`, `home_runs_allowed`, `pitches_thrown` | Placeholder feature framework exists; real logs not added | 2 |
| Bullpen usage | Measure recent bullpen fatigue and availability | `game_date`, `game_pk`, `team`, `bullpen_innings`, `bullpen_pitches`, `relievers_used`, `high_leverage_relievers_used`, `extra_innings_game` | Placeholder feature framework exists; real logs not added | 2 |
| Batting/lineup strength | Capture expected offensive quality before game time | `game_date`, `team`, projected lineup or confirmed lineup, hitter quality metrics | Not added | 3 |
| Park/weather | Account for run environment and game conditions | `game_date`, `home_team`, `park`, `temperature`, `wind_speed`, `wind_direction`, `precipitation`, roof status | Not added | 3 |
| Travel/schedule | Add travel fatigue, time zones, and schedule compression | `game_date`, `team`, previous game location, current game location, time zone, distance traveled | Partial schedule features exist; travel data not added | 3 |
| Statcast pitcher quality | Improve pitcher estimates beyond surface stats | `pitcher_name`, date, pitch velocity, movement, whiff rate, hard-hit rate, expected stats | Not added | 4 |

Sportsbook odds are the first priority because they define the benchmark. The project should not claim sportsbook-beating performance until real non-synthetic odds are merged and evaluated.
