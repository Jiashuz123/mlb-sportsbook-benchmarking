# Advanced Data Roadmap

The current sportsbook benchmark shows no robust market edge. The next useful step is not a larger backtest alone; it is better data that can plausibly explain where the market might be slow or imprecise.

## Priority Data Sources

1. Multiple sportsbook lines and best available price
   - Helps determine whether a model edge exists at prices a bettor could actually obtain.

2. Verified opening and closing odds
   - Opening odds support pre-game bet simulation.
   - Closing odds support closing line value evaluation.

3. Confirmed lineups
   - Needed to measure missing regulars, lineup strength, platoon balance, and late scratches.

4. Platoon splits
   - Useful because MLB offensive quality depends heavily on batter handedness versus pitcher handedness.

5. Statcast quality metrics
   - Potential pitcher features: velocity, xwOBA allowed, hard-hit rate, barrel rate, pitch-mix changes.
   - Potential team features: xwOBA last 14 days, hard-hit rate, strikeout rate, platoon quality.

6. High-leverage bullpen availability
   - Retrosheet gives useful workload proxies, but richer leverage or role data would improve closer/setup availability estimates.

7. Weather and park factors
   - Temperature, wind, humidity, roof status, altitude, and park run environment can affect scoring and moneyline value.

8. Injury and news feeds
   - Needed for pre-game availability and late-breaking information.

9. Line movement and stale-line detection
   - Helps identify whether model disagreement is real information or simply a stale price.

## Research Rule

No profitability claim should be made until a strategy is selected on validation data and remains positive across multiple test folds using real offered prices.
