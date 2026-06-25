import pandas as pd

bangalore = pd.read_csv("data/bangalore.csv")
delhi = pd.read_csv("data/delhi.csv")
pune = pd.read_csv("data/pune.csv")

print("\nBANGALORE")
print(bangalore.columns.tolist())

print("\nDELHI")
print(delhi.columns.tolist())

print("\nPUNE")
print(pune.columns.tolist())