
# ==========================================
# PREDICTIVE MAINTENANCE PROJECT
# STEP 1: DATA LOADING AND UNDERSTANDING
# ==========================================

# Import required libraries
import pandas as pd
import numpy as np

# ------------------------------------------
# 1. Load the dataset
# ------------------------------------------

file_path = "data/raw/ai4i2020.csv"

df = pd.read_csv(file_path)

print("\n========== DATASET LOADED SUCCESSFULLY ==========\n")

# ------------------------------------------
# 2. Display first five records
# ------------------------------------------

print("First 5 records:")
print(df.head())

# ------------------------------------------
# 3. Display last five records
# ------------------------------------------

print("\nLast 5 records:")
print(df.tail())

# ------------------------------------------
# 4. Display dataset dimensions
# ------------------------------------------

print("\nDataset Shape:")
print(df.shape)

print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

# ------------------------------------------
# 5. Display column names
# ------------------------------------------

print("\nColumn Names:")

for column in df.columns:
    print(column)

# ------------------------------------------
# 6. Display data types
# ------------------------------------------

print("\nData Types:")
print(df.dtypes)

# ------------------------------------------
# 7. Dataset information
# ------------------------------------------

print("\nDataset Information:")
df.info()

# ------------------------------------------
# 8. Check missing values
# ------------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# ------------------------------------------
# 9. Check duplicate records
# ------------------------------------------

print("\nDuplicate Records:")
print(df.duplicated().sum())

# ------------------------------------------
# 10. Statistical summary
# ------------------------------------------

print("\nStatistical Summary:")
print(df.describe())

# ------------------------------------------
# 11. Target variable distribution
# ------------------------------------------

print("\nMachine Failure Distribution:")
print(df["Machine failure"].value_counts())

print("\nMachine Failure Percentage:")
print(
    df["Machine failure"]
    .value_counts(normalize=True) * 100
)

# ------------------------------------------
# END
# ------------------------------------------

print("\n========== DATA UNDERSTANDING COMPLETED ==========")
