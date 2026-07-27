# World Cup Prediction

A linear regression model that predicts home team goals in international football matches. Trained on a historical dataset of match results dating back to 1872.

## What it does

The model takes simple match context (is it a World Cup game? is it at a neutral venue? is it a qualifier or a friendly?) and predicts how many goals the home team is likely to score.

It is not trying to be a sophisticated betting model. It is a straightforward exploration of how match context alone correlates with scoring.

## How it works

1. Loads a CSV of historical international football results
2. Engineers features: whether the match is a World Cup game, a qualifier, a friendly, or at a neutral venue
3. Trains a linear regression on those features to predict home team goals
4. Prints the model summary (intercept, coefficients, MSE, R-squared)

## Running it

```bash
pip install -r requirements.txt
python src/train_model.py
```

## Data

The dataset (`data/football_results.csv`) contains international football results from 1872 onwards. Columns: date, home_team, away_team, home_score, away_score, tournament, city, country, neutral.
