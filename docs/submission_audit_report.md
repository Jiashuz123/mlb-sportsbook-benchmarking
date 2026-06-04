# Submission Audit Report

## Final Project Claim

I built a reproducible MLB sportsbook-benchmarking pipeline that predicts and calibrates pre-game win probabilities, compares them against real sportsbook moneyline probabilities, and honestly tests whether the model adds value beyond the market. The current evidence does not support a robust sportsbook-beating claim.

## README Completeness

- Project overview: complete
- Motivation / why this was built: complete
- Pipeline architecture: complete
- Setup instructions: complete
- Usage instructions: complete
- Data source instructions: complete
- Results: complete
- Limitations: complete
- Final conclusion: complete
- AI usage disclosure: complete
- Citations / acknowledgements: complete
- Links to final docs: complete
- Reproducibility notes: complete

## Video Requirements

- Q1, why did I build this: answered in `docs/video_outline_final.md` and `docs/video_script_final.md`
- Q2, how exactly does the product work: answered in `docs/video_outline_final.md` and `docs/video_script_final.md`
- Q3, potential use cases and impact: answered in `docs/video_outline_final.md` and `docs/video_script_final.md`
- Q4, what more would I add: answered in `docs/video_outline_final.md` and `docs/video_script_final.md`

## Integrity And Disclosure

- AI disclosure is present in `README.md` and `docs/ai_usage_disclosure.md`.
- Synthetic odds are clearly labeled as pipeline tests only.
- Elo proxy odds are not described as real market prices.
- Kaggle odds are described as a real sportsbook benchmark fallback with a single moneyline column.
- Retrosheet raw files are described as local raw inputs and are not committed.
- No robust sportsbook-beating claim is made.

## Results Consistency

Early model:

- 2019-2024 dataset: `13,045` MLB games
- Elo overall log loss: `0.6848`
- Logistic model 2024 test log loss: `0.6843`
- Platt calibrated 2024 test log loss: `0.6835`

Kaggle sportsbook benchmark:

- Kaggle odds match rate: `97.31%`
- 2021 sportsbook market log loss: `0.669462`
- 2021 calibrated model log loss: `0.675423`
- 2021 blended model log loss: `0.669280`
- Standalone model Brier Skill Score vs sportsbook: `-0.012194`
- Blended model Brier Skill Score vs sportsbook: `0.000352`

Walk-forward stability:

- Blend beat sportsbook on test folds: `0 / 3`
- Average blend Brier Skill Score vs sportsbook: `-0.000151`
- No threshold was positive across all checked years

Retrosheet enhanced features:

- `pitcher_game_logs.csv`: `190,317` rows
- `bullpen_game_logs.csv`: `45,452` rows
- Retrosheet team-game merge match rate: `99.83%`
- `pitcher_feature_source`: `real_logs`
- `bullpen_feature_source`: `real_logs`
- Enhanced feature table: `22,765` rows
- Leakage validation: passed
- Enhanced model beat sportsbook in only `1 / 3` folds
- No robust sportsbook-beating claim is supported

## Raw Data And File Hygiene

- `.gitignore` includes `__pycache__/`, `.ipynb_checkpoints/`, `.venv/`, `*.pyc`, `data/raw/retrosheet/*.csv`, `data/raw/retrosheet/*.zip`, and `data/raw/odds/*.zip`.
- Raw Retrosheet CSV/zip files should not be committed.
- Raw Kaggle odds zip files should not be committed.
- No tracked files larger than 50 MB were found during the audit.
- No files were staged before the final commit preparation.

## Syntax Check

`python -m compileall src` completed successfully with no syntax errors.

## Remaining Limitations

- Kaggle odds have one moneyline column and do not support verified opening/closing separation.
- Closing line value is not evaluated from Kaggle odds.
- Current models do not stably beat sportsbook probabilities.
- Backtest ROI is not stable across years or thresholds.
- The project lacks real-time lineups, injuries, weather, park factors, and line movement.
- Raw data must be downloaded and placed manually for full reproduction.

## Recommended Video Demo Flow

1. Show the README overview and final conclusion.
2. Show the repository structure.
3. Show the pipeline scripts in `src/`.
4. Show the Kaggle sportsbook benchmark summary.
5. Show the walk-forward stability summary.
6. Show the enhanced Retrosheet feature summary.
7. Explain why the final claim is conservative.
8. Close with future work: verified opening/closing odds, CLV, richer baseball context, and a dashboard.

## Selective Edge Merge Note

Selective-edge branch merged. The selective betting experiment found no stable edge; all walk-forward folds selected `no_bet` under validation-only rules. This reinforces the final conclusion that no robust sportsbook-beating claim is supported.
