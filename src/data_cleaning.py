import re
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = BASE_DIR / "data" / "merged_house_data.csv"
OUTPUT_PATH = BASE_DIR / "data" / "cleaned_house_data.csv"

SQ_METER_TO_SQFT = 10.7639
SQ_YARD_TO_SQFT = 9.0


def clean_area(value):
    """
    Convert Area into numeric square feet.

    Handles examples like:
    - 1200
    - 2100-2850
    - 100 Sq. Meter
    - 150 Sq. Yards
    """
    if pd.isna(value):
        return np.nan

    text = str(value).strip().lower().replace(",", "")
    numbers = re.findall(r"\d+\.?\d*", text)

    if not numbers:
        return np.nan

    numbers = [float(number) for number in numbers]
    area = sum(numbers) / len(numbers)

    if any(unit in text for unit in ["sq. meter", "sq meter", "sqm", "square meter"]):
        area *= SQ_METER_TO_SQFT
    elif any(unit in text for unit in ["sq. yard", "sq yard", "sqyd", "square yard"]):
        area *= SQ_YARD_TO_SQFT

    return area


def clean_bhk(value):
    """
    Extract number from BHK values.

    Examples:
    - "2 BHK" -> 2
    - "4 Bedroom" -> 4
    """
    if pd.isna(value):
        return np.nan

    match = re.search(r"\d+", str(value))
    if match:
        return float(match.group())

    return np.nan


def clean_categorical(value):
    """Standardize text columns and replace empty values with Unknown."""
    if pd.isna(value):
        return "Unknown"

    text = str(value).strip()
    if text == "":
        return "Unknown"

    return " ".join(text.split()).title()


def build_cleaning_audit(df):
    """Create counts that show which cleaning concepts were present in the data."""
    audit = {}

    audit["Duplicate rows"] = int(df.duplicated().sum())

    missing_columns = ["BHK", "Bathroom", "Balcony", "Parking"]
    audit["Missing values before cleaning"] = {
        column: int(df[column].isna().sum()) if column in df.columns else "Column missing"
        for column in missing_columns
    }

    if "Area" in df.columns:
        area_text = df["Area"].astype(str).str.lower()
        audit["Area ranges like 2100-2850"] = int(area_text.str.contains(r"\d+\s*-\s*\d+", regex=True).sum())
        audit["Area values with Sq. Meter"] = int(area_text.str.contains("sq. meter|sq meter|sqm|square meter", regex=True).sum())
        audit["Area values with Sq. Yard"] = int(area_text.str.contains("sq. yard|sq yard|sqyd|square yard", regex=True).sum())
        audit["Area values not directly numeric"] = int(pd.to_numeric(df["Area"], errors="coerce").isna().sum())
    else:
        audit["Area column"] = "Column missing"

    if "BHK" in df.columns:
        bhk_text = df["BHK"].astype(str)
        audit["BHK values containing text"] = int(bhk_text.str.contains(r"[A-Za-z]", regex=True).sum())
        cleaned_bhk = df["BHK"].apply(clean_bhk)
        audit["BHK greater than 10 before removal"] = int((cleaned_bhk > 10).sum())
    else:
        audit["BHK column"] = "Column missing"

    if "Bathroom" in df.columns:
        bathrooms = pd.to_numeric(df["Bathroom"], errors="coerce")
        audit["Bathroom greater than 10 before removal"] = int((bathrooms > 10).sum())
    else:
        audit["Bathroom column"] = "Column missing"

    if "Price" in df.columns:
        prices = pd.to_numeric(df["Price"], errors="coerce")
        audit["Price <= 1 before removal"] = int((prices <= 1).sum())
    else:
        audit["Price column"] = "Column missing"

    return audit


def print_cleaning_audit(audit):
    print("\nCleaning concept check:")
    print("- Duplicate Removal:", audit["Duplicate rows"], "duplicate rows found")
    print("- Missing Value Imputation candidates:", audit["Missing values before cleaning"])
    print("- Median will be used for: BHK and Bathroom")
    print("- Outlier Removal candidates:")
    print("  Area <= 100, Price <= 1, BHK > 10, Bathroom > 10")
    print("- Data Type Conversion needed for Area/BHK/numeric columns")
    print("- Feature Cleaning will standardize categorical text columns")

    print("\nDetailed issues found before cleaning:")
    for key, value in audit.items():
        if key != "Missing values before cleaning":
            print(f"{key}: {value}")


def clean_house_data(input_path=INPUT_PATH, output_path=OUTPUT_PATH):
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)
    rows_before = len(df)

    audit = build_cleaning_audit(df)
    print_cleaning_audit(audit)

    df = df.drop_duplicates()

    required_columns = ["Area", "BHK", "Bathroom", "Balcony", "Parking", "Price"]
    for column in required_columns:
        if column not in df.columns:
            df[column] = np.nan

    df["Area"] = df["Area"].apply(clean_area)
    df["BHK"] = df["BHK"].apply(clean_bhk)

    numeric_columns = ["Bathroom", "Balcony", "Parking", "Price"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["BHK"] = df["BHK"].fillna(df["BHK"].median())
    df["Bathroom"] = df["Bathroom"].fillna(df["Bathroom"].median())
    df["Balcony"] = df["Balcony"].fillna(0)
    df["Parking"] = df["Parking"].fillna(0)

    categorical_columns = [
        "City",
        "Location",
        "Area_Type",
        "Availability",
        "Furnishing",
        "Property_Type",
    ]

    for column in categorical_columns:
        if column not in df.columns:
            df[column] = "Unknown"

        df[column] = df[column].apply(clean_categorical)

    df = df.dropna(subset=["Area", "Price", "BHK", "Bathroom"])

    df = df[df["Area"] > 100]
    df = df[df["Price"] > 1]
    df = df[df["BHK"] <= 10]
    df = df[df["Bathroom"] <= 10]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print("\nCleaning completed successfully.")
    print(f"Rows before cleaning: {rows_before}")
    print(f"Rows after cleaning: {len(df)}")
    print("\nMissing values after cleaning:")
    print(df.isnull().sum())
    print(f"\nSaved cleaned data to: {output_path}")

    return df


if __name__ == "__main__":
    clean_house_data()

