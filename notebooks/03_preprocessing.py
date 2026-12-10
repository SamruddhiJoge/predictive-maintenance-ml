
# ==========================================================
# PREDICTIVE MAINTENANCE PROJECT
# STEP 3: DATA PREPROCESSING AND FEATURE ENGINEERING
# ==========================================================

import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# ----------------------------------------------------------
# 1. LOAD DATASET
# ----------------------------------------------------------

file_path = "data/raw/ai4i2020.csv"

df = pd.read_csv(file_path)

print("\n========== DATA PREPROCESSING STARTED ==========\n")

print("Original Dataset Shape:", df.shape)

# ----------------------------------------------------------
# 2. REMOVE DUPLICATE RECORDS
# ----------------------------------------------------------

print("\nDuplicate Records Before Cleaning:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:")
print(df.shape)

# ----------------------------------------------------------
# 3. HANDLE MISSING VALUES
# ----------------------------------------------------------

print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# ----------------------------------------------------------
# 4. SELECT FEATURES AND TARGET
# ----------------------------------------------------------

# Features selected for machine failure prediction

feature_columns = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

target_column = "Machine failure"

X = df[feature_columns].copy()
y = df[target_column].copy()

print("\nSelected Features:")
print(X.columns.tolist())

print("\nTarget Variable:")
print(target_column)

# ----------------------------------------------------------
# 5. FEATURE ENGINEERING
# ----------------------------------------------------------

# Feature 1: Temperature Difference

X["Temperature Difference [K]"] = (
    X["Process temperature [K]"]
    - X["Air temperature [K]"]
)

# Feature 2: Estimated Mechanical Power
# Power = Torque x Angular Velocity
# Angular velocity = 2*pi*RPM/60

X["Estimated Power [W]"] = (
    X["Torque [Nm]"]
    * X["Rotational speed [rpm]"]
    * (2 * np.pi / 60)
)

print("\nNew Features Created:")
print("1. Temperature Difference [K]")
print("2. Estimated Power [W]")

print("\nUpdated Feature Shape:")
print(X.shape)

# ----------------------------------------------------------
# 6. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ----------------------------------------------------------

categorical_features = ["Type"]

numerical_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temperature Difference [K]",
    "Estimated Power [W]"
]

print("\nCategorical Features:")
print(categorical_features)

print("\nNumerical Features:")
print(numerical_features)

# ----------------------------------------------------------
# 7. SPLIT DATA INTO TRAINING AND TESTING SETS
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting Target Distribution:")
print(y_test.value_counts(normalize=True))

# ----------------------------------------------------------
# 8. CREATE NUMERICAL PREPROCESSING PIPELINE
# ----------------------------------------------------------

numerical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)

# ----------------------------------------------------------
# 9. CREATE CATEGORICAL PREPROCESSING PIPELINE
# ----------------------------------------------------------

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

# ----------------------------------------------------------
# 10. COMBINE BOTH PREPROCESSING PIPELINES
# ----------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numerical_transformer,
            numerical_features
        ),
        (
            "categorical",
            categorical_transformer,
            categorical_features
        )
    ]
)

# ----------------------------------------------------------
# 11. FIT ON TRAINING DATA ONLY
# ----------------------------------------------------------

X_train_processed = preprocessor.fit_transform(X_train)

# Only transform test data.
# Never fit preprocessing on test data.

X_test_processed = preprocessor.transform(X_test)

print("\nPreprocessing Completed!")

print("Processed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)

# ----------------------------------------------------------
# 12. CREATE OUTPUT FOLDER
# ----------------------------------------------------------

os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ----------------------------------------------------------
# 13. SAVE PROCESSED DATA
# ----------------------------------------------------------

# Convert transformed arrays into DataFrames

feature_names = preprocessor.get_feature_names_out()

X_train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

X_test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

# Reset indexes before combining features and target

y_train_df = y_train.reset_index(drop=True)
y_test_df = y_test.reset_index(drop=True)

train_df = pd.concat(
    [X_train_df, y_train_df.rename(target_column)],
    axis=1
)

test_df = pd.concat(
    [X_test_df, y_test_df.rename(target_column)],
    axis=1
)

train_df.to_csv(
    "data/processed/train.csv",
    index=False
)

test_df.to_csv(
    "data/processed/test.csv",
    index=False
)

# ----------------------------------------------------------
# 14. SAVE PREPROCESSOR
# ----------------------------------------------------------

import joblib

joblib.dump(
    preprocessor,
    "models/preprocessor.pkl"
)

# ----------------------------------------------------------
# 15. FINAL SUMMARY
# ----------------------------------------------------------

print("\n========== PREPROCESSING SUMMARY ==========")

print("Original Records:", len(df))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("\nTraining Dataset Saved:")
print("data/processed/train.csv")

print("\nTesting Dataset Saved:")
print("data/processed/test.csv")

print("\nPreprocessor Saved:")
print("models/preprocessor.pkl")

print("\n========== STEP 3 COMPLETED SUCCESSFULLY ==========\n")
