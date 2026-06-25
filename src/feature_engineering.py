from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = BASE_DIR / "data" / "cleaned_house_data.csv"
OUTPUT_PATH = BASE_DIR / "data" / "final_house_data.csv"


def get_house_size_category(bhk):
    """Convert BHK count into a readable house size category."""
    if bhk == 1:
        return "Small"
    if bhk == 2:
        return "Medium"
    if bhk == 3:
        return "Large"
    if 4 <= bhk <= 5:
        return "Very Large"
    return "Luxury"


def reduce_rare_locations(df, minimum_count=10):
    """Replace locations appearing less than minimum_count times with Other."""
    location_counts = df["Location"].value_counts()
    rare_locations = location_counts[location_counts < minimum_count].index

    df["Location"] = df["Location"].replace(rare_locations, "Other")

    return df


def engineer_features(input_path=INPUT_PATH, output_path=OUTPUT_PATH):
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)

    required_columns = ["Price", "Area", "BHK", "Location"]
    missing_columns = [column for column in required_columns if column not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    unique_locations_before = df["Location"].nunique()

    df["Price_Per_Sqft"] = df["Price"] * 100000 / df["Area"]
    df["House_Size_Category"] = df["BHK"].apply(get_house_size_category)

    df = reduce_rare_locations(df, minimum_count=10)

    unique_locations_after = df["Location"].nunique()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("Feature engineering completed successfully.")
    print(f"Number of unique locations before: {unique_locations_before}")
    print(f"Number of unique locations after: {unique_locations_after}")
    print(f"\nSaved final data to: {output_path}")
    print("\nFirst 5 rows:")
    print(df.head())

    return df


if __name__ == "__main__":
    engineer_features()
