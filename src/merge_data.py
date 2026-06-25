import pandas as pd


def load_bangalore(path="data/bangalore.csv"):
    df = pd.read_csv(path)

    df = df.rename(columns={
        "total_sqft": "Area",
        "size": "BHK",
        "bath": "Bathroom",
        "location": "Location",
        "price": "Price",
        "area_type": "Area_Type",
        "availability": "Availability",
        "balcony": "Balcony",
    })

    df["City"] = "Bangalore"
    df["Price"] = df["Price"]  # already in lakhs

    return df


def load_delhi(path="data/delhi.csv"):
    df = pd.read_csv(path)

    df = df.rename(columns={
        "Area": "Area",
        "BHK": "BHK",
        "Bathroom": "Bathroom",
        "Locality": "Location",
        "Price": "Price",
        "Furnishing": "Furnishing",
        "Parking": "Parking",
        "Status": "Availability",
        "Type": "Property_Type",
    })

    df["City"] = "Delhi"
    df["Price"] = df["Price"] / 100000  # rupees to lakhs

    return df


def load_pune(path="data/pune.csv"):
    df = pd.read_csv(path)

    df = df.rename(columns={
        "total_sqft": "Area",
        "size": "BHK",
        "bath": "Bathroom",
        "site_location": "Location",
        "price": "Price",
        "area_type": "Area_Type",
        "availability": "Availability",
        "balcony": "Balcony",
    })

    df["City"] = "Pune"
    df["Price"] = df["Price"]  # already in lakhs

    return df


def merge_datasets():
    bangalore = load_bangalore()
    delhi = load_delhi()
    pune = load_pune()

    common_columns = [
        "City",
        "Location",
        "Area",
        "BHK",
        "Bathroom",
        "Price",
        "Area_Type",
        "Availability",
        "Balcony",
        "Furnishing",
        "Parking",
        "Property_Type",
    ]

    for df in [bangalore, delhi, pune]:
        for col in common_columns:
            if col not in df.columns:
                df[col] = None

    merged_df = pd.concat(
        [
            bangalore[common_columns],
            delhi[common_columns],
            pune[common_columns],
        ],
        ignore_index=True
    )

    return merged_df


if __name__ == "__main__":
    df = merge_datasets()
    df.to_csv("data/merged_house_data.csv", index=False)

    print("Merged dataset created successfully.")
    print(df.shape)
    print(df.head())