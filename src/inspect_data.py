import pandas as pd


DATASETS = {
    "Bangalore": "data/bangalore.csv",
    "Delhi": "data/delhi.csv",
    "Pune": "data/pune.csv",
}


def inspect_dataset(city, path):
    df = pd.read_csv(path)

    print(f"\n{'=' * 50}")
    print(f"{city} Dataset")
    print(f"{'=' * 50}")

    print("\nShape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())


def main():
    for city, path in DATASETS.items():
        inspect_dataset(city, path)


if __name__ == "__main__":
    main()

