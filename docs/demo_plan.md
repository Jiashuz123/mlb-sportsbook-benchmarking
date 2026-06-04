# Demo Plan

## Goal

Show the project as a reproducible sportsbook-benchmarking system, not as an unsupported betting-profit claim.

## Demo Checklist

- Show `README.md`.
- Show the repository structure.
- Show key processed files in `data/processed/`.
- Show the main scripts in `src/`.
- Show `outputs/kaggle_market_evaluation_summary.txt`.
- Show `outputs/walk_forward_summary.txt`.
- Show `outputs/backtest_stability_summary.txt`.
- Show `outputs/enhanced_market_model_summary.txt`.
- End on the final conclusion: the current model does not support a robust sportsbook-beating claim.

## Optional Lightweight Commands

These are reasonable to run during the video if time allows:

```bash
python src/evaluate_kaggle_market.py
python src/walk_forward_market_eval.py
```

Do not run heavy data collection, full Retrosheet parsing, or full historical rebuilds during the video. Those scripts are part of the reproducible pipeline, but they are better shown as files and output summaries.

## Suggested Flow

1. Start with the README project overview.
2. Explain that the project evolved from MLB prediction to sportsbook benchmarking.
3. Show the pipeline scripts.
4. Show the Kaggle sportsbook benchmark summary.
5. Show the walk-forward stability summary.
6. Show the Retrosheet enhanced model summary.
7. Explain why the final claim is conservative.
8. Close with future work.
