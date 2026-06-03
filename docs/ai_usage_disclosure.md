# AI Usage Disclosure

## What AI Helped With

AI coding assistance was used for:

- Creating the initial project skeleton.
- Drafting modular Python scripts.
- Adding command-line interfaces.
- Writing validation and audit checks.
- Debugging pipeline issues.
- Drafting README and course documentation.

## What the Human Developer Controlled

The human developer controlled:

- Project scope and goals.
- The choice to focus on pre-game MLB win probability.
- The decision to prioritize leakage-safe features.
- Evaluation design and metric selection.
- Interpretation of results.
- The decision not to claim real market performance without real odds.
- Final review and validation.

## Limitations of AI Assistance

AI assistance can produce plausible code that still needs verification. It can also overstate results if not carefully directed. For this project, outputs were reviewed with explicit checks for leakage, missing values, duplicate game IDs, probability bounds, calibration behavior, and synthetic data labeling.

AI did not independently train or validate the model. It assisted with code and documentation while the developer directed the workflow.

## How Outputs Were Verified

The project includes:

- Dataset audits.
- Feature leakage checks.
- Model sanity checks.
- Calibration metrics.
- Odds merge audits.
- Synthetic odds warnings.
- Backtest summaries that distinguish proxy, synthetic, and real-market paths.

Synthetic odds were clearly labeled as test data and were not used to make real market claims.
