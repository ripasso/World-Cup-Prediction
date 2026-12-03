# World Cup Prediction

**How much does match context alone (World Cup, qualifier, friendly, neutral venue) tell you about how many goals the home team scores? I trained a linear regression on 49,000+ international matches since 1872 to find out.**

[![CI](https://github.com/ripasso/World-Cup-Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/ripasso/World-Cup-Prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3-3776ab)
![scikit-learn](https://img.shields.io/badge/scikit--learn-linear%20regression-f7931e)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

---

## Result

```text
Rows used: 49453
Intercept: 1.92
  is_world_cup   -0.020 goals
  neutral        -0.173 goals
  is_qualifying  -0.112 goals
  is_friendly    -0.205 goals
Mean Squared Error: 3.15
R^2 score: 0.00
Prediction for a home team in a World Cup match at a non-neutral venue: 1.90 goals
```

This is the real output of `python src/train_model.py`, and CI runs it on every push.

**What it shows:** context alone explains almost none of the variation in home goals (R² ≈ 0). The coefficients still match intuition. Playing at a neutral venue costs the "home" team about 0.17 goals, which is the home advantage disappearing. Friendlies and qualifiers come out slightly lower-scoring than the baseline. To actually predict scores you need information about the teams themselves (ratings, recent form), which is the obvious next step.

## How it works

```mermaid
flowchart LR
    A["football_results.csv<br/>49k matches, 1872–"] --> B["Feature engineering<br/>world cup · qualifier · friendly · neutral"]
    B --> C["70/30 train/test split<br/>(random_state=42)"]
    C --> D["LinearRegression"]
    D --> E["MSE, R², coefficients,<br/>example prediction"]
```

1. Load the historical results and coerce the scores to numbers.
2. Turn the tournament name and venue into four binary features.
3. Fit a linear regression on 70% of matches to predict home goals.
4. Evaluate on the held-out 30% and print the coefficients.

## Run locally

```bash
git clone https://github.com/ripasso/World-Cup-Prediction.git
cd World-Cup-Prediction
pip install -r requirements.txt
python src/train_model.py
```

## Data

`data/football_results.csv` holds international football results from 1872 onwards, with the columns `date, home_team, away_team, home_score, away_score, tournament, city, country, neutral`.

## Next steps

- Add team-strength features (Elo rating, rolling goal difference) so the model has something that varies between teams.
- Predict the match outcome (win, draw, loss) with a classifier instead of home goals with a regressor.

## License

[MIT](LICENSE)
