import pandas as pd

data = pd.read_csv("dataset.csv")  # replace with actual filename

print("=== First 5 Rows ===")
print(data.head())

print("\n=== Columns ===")
print(data.columns)

print("\n=== Info ===")
print(data.info())

print("\n=== Summary Statistics ===")
print(data.describe())

print("\n=== Missing Values ===")
print(data.isnull().sum())
