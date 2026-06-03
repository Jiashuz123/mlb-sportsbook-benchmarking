# Sportsbook Benchmarking Plan

## Why The Current Model Is Not Enough

The current model beats simple baselines such as a 0.50 probability, historical home win rate, and an Elo proxy in some probability metrics. That is useful for model development, but it is not enough to claim market value.

Sportsbooks and prediction markets already encode a large amount of information into their prices. A model that beats naive baselines can still be worse than the sportsbook-implied probability. The next project phase should therefore ask a harder question: can the model add information beyond market prices?

## Why Sportsbook Implied Probability Is The Correct Benchmark

The sportsbook moneyline is the practical benchmark because it is the price a bettor or market participant would actually face. After converting moneylines to no-vig implied probabilities, the sportsbook probability represents the market's estimate of each team's chance to win.

If the model cannot improve on sportsbook probabilities, then it may still be educational, but it should not be treated as market-beating.

## Definition Of Success

The project should only claim progress toward sportsbook value if the model shows:

- Lower log loss than sportsbook implied probability.
- Lower Brier score than sportsbook implied probability.
- Positive Brier Skill Score versus sportsbook.
- Positive closing line value.
- Positive ROI after vig and realistic market friction.

## Data Still Needed

The next modeling phase needs real historical market and baseball context data:

- Opening moneylines.
- Closing moneylines.
- Starting pitchers.
- Bullpen usage.
- Lineups.
- Statcast features.
- Weather and park factors.
- Travel and schedule features.

## Warning

No real market claims should be made until real non-synthetic odds are merged. Current proxy and synthetic odds tests only validate the pipeline. They do not show that the model beats a sportsbook.
