import pandas as pd
# Load dataset
#Read CSV file into DataFrame
data = pd.read_csv("MLdata/household_water_consumption.csv")

print("First 5 rows of dataset:")  ## 5 rows are by default.
print(data.head(10))

print("\nDataset shape (rows, columns):")
print(data.shape)

print("\nColumn names:")
print(data.columns)

print("\nMissing values in each column:")
print(data.isnull().sum())