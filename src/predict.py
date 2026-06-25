from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

REQUIRED_FEATURES = [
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


def load_model(model_path=MODEL_PATH):
    """Load the trained house price prediction model."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. Run src/train_model.py first."
        )

    return joblib.load(model_path)


def validate_input(input_data):
    """Check that all required model input fields are present."""
    missing_features = [
        feature for feature in REQUIRED_FEATURES if feature not in input_data
    ]

    if missing_features:
        raise ValueError(f"Missing required input fields: {missing_features}")

    return input_data


def predict_price(input_data, model=None):
    """
    Predict house price in lakhs.

    input_data should be a dictionary with the same features used in training.
    """
    if model is None:
        model = load_model()

    validated_data = validate_input(input_data)
    input_df = pd.DataFrame([validated_data], columns=REQUIRED_FEATURES)

    print("\nInput data for prediction:")
    print(input_df)

    prediction = model.predict(input_df)[0]
    return float(prediction)


if __name__ == "__main__":
    sample_input = {
        "City": "Bangalore",
        "Location": "Whitefield",
        "Area": 1200,
        "BHK": 2,
        "Bathroom": 2,
        "Balcony": 1,
        "Parking": 1,
        "Area_Type": "Super Built-Up Area",
        "Availability": "Ready To Move",
        "Furnishing": "Semi-Furnished",
        "Property_Type": "Apartment",
        "House_Size_Category": "Medium",
    }
    
    print("Loading trained model...")
    predicted_price = predict_price(sample_input)

    print("\nPrediction completed successfully.")
    print(f"Predicted House Price: {predicted_price:.2f} lakhs")
