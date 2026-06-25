from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from xgboost import XGBRegressor

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "final_house_data.csv"
REPORT_PATH = BASE_DIR / "reports" / "model_comparison.csv"
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"


TARGET_COLUMN = "Price"

FEATURE_COLUMNS = [
    "City",
    "Location",
    "Area",
    "BHK",
    "Bathroom",
    "Balcony",
    "Parking",
    "Area_Type",
    "Availability",
    "Furnishing",
    "Property_Type",
    "House_Size_Category",
]


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    return df


def validate_columns(df):
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_columns = [column for column in required_columns if column not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")


def build_preprocessor(X):
    categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_columns = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns,
            ),
            (
                "numeric",
                "passthrough",
                numeric_columns,
            ),
        ]
    )

    return preprocessor


def get_models():
    models = {
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
            objective="reg:squarederror",
        ),
        "CatBoost": CatBoostRegressor(
            iterations=300,
            learning_rate=0.05,
            depth=6,
            random_state=42,
            verbose=0,
        ),
    }

    return models


def evaluate_model(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    return r2, rmse, mae


def train_models():
    df = load_data()
    validate_columns(df)

    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    preprocessor = build_preprocessor(X)
    models = get_models()

    results = []
    best_model = None
    best_model_name = None
    best_r2_score = -np.inf

    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        r2, rmse, mae = evaluate_model(y_test, predictions)

        results.append(
            {
                "Model": model_name,
                "R2": r2,
                "RMSE": rmse,
                "MAE": mae,
            }
        )

        if r2 > best_r2_score:
            best_r2_score = r2
            best_model = pipeline
            best_model_name = model_name

    comparison_df = pd.DataFrame(results).sort_values(
        by="R2",
        ascending=False,
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    comparison_df.to_csv(REPORT_PATH, index=False)
    joblib.dump(best_model, MODEL_PATH)

    print("\nModel Comparison:")
    print(comparison_df)

    print(f"\nBest Model: {best_model_name}")
    print(f"Best R2 Score: {best_r2_score:.4f}")

    print(f"\nModel comparison saved to: {REPORT_PATH}")
    print(f"Best model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_models()
