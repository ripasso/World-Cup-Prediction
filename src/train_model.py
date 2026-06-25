from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "football_results.csv"
LEGACY_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "football_matches.csv"


def load_data():
    data_path = DATA_PATH if DATA_PATH.exists() else LEGACY_DATA_PATH
    df = pd.read_csv(data_path)
    print(f"Loaded dataset from {data_path.name}:")
    print(df.head(5).to_string(index=False))
    return df


def prepare_training_data(df):
    df = df.copy()
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    df["neutral"] = df["neutral"].astype(str).str.upper().eq("TRUE").astype(int)
    df["tournament"] = df["tournament"].astype(str).str.strip()

    df["is_world_cup"] = df["tournament"].str.contains("World Cup", case=False, na=False).astype(int)
    df["is_qualifying"] = df["tournament"].str.contains("Qualification", case=False, na=False).astype(int)
    df["is_friendly"] = df["tournament"].str.contains("Friendly", case=False, na=False).astype(int)

    df = df.dropna(subset=["home_score", "tournament"])
    return df


def train_model():
    df = load_data()
    df = prepare_training_data(df)

    X = df[["is_world_cup", "neutral", "is_qualifying", "is_friendly"]]
    y = df["home_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    return model, mse, r2, df


def main():
    model, mse, r2, df = train_model()

    print("\nModel summary")
    print("-------------")
    print(f"Rows used: {len(df)}")
    print(f"Intercept: {model.intercept_:.2f}")
    print(f"Slope for World Cup context: {model.coef_[0]:.3f} goals")
    print(f"Mean Squared Error: {mse:.2f}")
    print(f"R^2 score: {r2:.2f}")

    world_cup_example = pd.DataFrame(
        [{"is_world_cup": 1, "neutral": 0, "is_qualifying": 0, "is_friendly": 0}]
    )
    predicted_goals = model.predict(world_cup_example)[0]
    print(
        f"Prediction for a home team in a World Cup match at a non-neutral venue: {predicted_goals:.2f} goals"
    )
if __name__ == "__main__":
    main()
