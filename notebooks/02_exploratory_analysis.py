
# ==========================================================
# PREDICTIVE MAINTENANCE PROJECT
# STEP 2: EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================================

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------
# 1. LOAD DATASET
# ----------------------------------------------------------

file_path = "data/raw/ai4i2020.csv"

df = pd.read_csv(file_path)

print("\n========== EXPLORATORY DATA ANALYSIS ==========\n")

# Create folder to save graphs
os.makedirs("reports/figures", exist_ok=True)

# Set graph style
sns.set_theme(style="whitegrid")

# ----------------------------------------------------------
# 2. BASIC DATASET INFORMATION
# ----------------------------------------------------------

print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nMachine Failure Distribution:")
print(df["Machine failure"].value_counts())

# ----------------------------------------------------------
# 3. MACHINE FAILURE DISTRIBUTION
# ----------------------------------------------------------

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Machine failure"
)

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No Failure, 1 = Failure)")
plt.ylabel("Number of Machines")

plt.tight_layout()
plt.savefig("reports/figures/01_failure_distribution.png")
plt.show()

# ----------------------------------------------------------
# 4. FAILURE PERCENTAGE
# ----------------------------------------------------------

failure_percentage = (
    df["Machine failure"]
    .value_counts(normalize=True) * 100
)

print("\nMachine Failure Percentage:")
print(failure_percentage)

# ----------------------------------------------------------
# 5. MACHINE FAILURE BY PRODUCT TYPE
# ----------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Type",
    hue="Machine failure"
)

plt.title("Machine Failure by Product Type")
plt.xlabel("Product Type")
plt.ylabel("Number of Records")
plt.legend(title="Machine Failure")

plt.tight_layout()
plt.savefig("reports/figures/02_failure_by_type.png")
plt.show()

# ----------------------------------------------------------
# 6. SENSOR FEATURE DISTRIBUTIONS
# ----------------------------------------------------------

sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for column in sensor_columns:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x=column,
        kde=True,
        bins=30
    )

    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.tight_layout()

    filename = column.replace(" ", "_")
    filename = filename.replace("[", "").replace("]", "")

    plt.savefig(
        f"reports/figures/distribution_{filename}.png"
    )

    plt.show()

# ----------------------------------------------------------
# 7. CORRELATION HEATMAP
# ----------------------------------------------------------

# Use sensor features and target only.
# Exclude identifiers and failure-mode columns to avoid leakage.

correlation_columns = sensor_columns + ["Machine failure"]

correlation_matrix = df[correlation_columns].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Sensor Features and Machine Failure Correlation")

plt.tight_layout()
plt.savefig("reports/figures/03_correlation_heatmap.png")
plt.show()

# ----------------------------------------------------------
# 8. TORQUE VS ROTATIONAL SPEED
# ----------------------------------------------------------

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Rotational speed [rpm]",
    y="Torque [Nm]",
    hue="Machine failure",
    alpha=0.6
)

plt.title("Torque vs Rotational Speed")
plt.xlabel("Rotational Speed (rpm)")
plt.ylabel("Torque (Nm)")

plt.tight_layout()
plt.savefig("reports/figures/04_torque_vs_speed.png")
plt.show()

# ----------------------------------------------------------
# 9. TOOL WEAR VS MACHINE FAILURE
# ----------------------------------------------------------

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Machine failure",
    y="Tool wear [min]"
)

plt.title("Tool Wear vs Machine Failure")
plt.xlabel("Machine Failure (0 = No Failure, 1 = Failure)")
plt.ylabel("Tool Wear (minutes)")

plt.tight_layout()
plt.savefig("reports/figures/05_tool_wear_vs_failure.png")
plt.show()

# ----------------------------------------------------------
# 10. AIR TEMPERATURE VS PROCESS TEMPERATURE
# ----------------------------------------------------------

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Air temperature [K]",
    y="Process temperature [K]",
    hue="Machine failure",
    alpha=0.6
)

plt.title("Air Temperature vs Process Temperature")
plt.xlabel("Air Temperature (K)")
plt.ylabel("Process Temperature (K)")

plt.tight_layout()
plt.savefig("reports/figures/06_temperature_relationship.png")
plt.show()

# ----------------------------------------------------------
# 11. AVERAGE SENSOR VALUES BY FAILURE STATUS
# ----------------------------------------------------------

print("\nAverage Sensor Values by Machine Failure:")

average_values = df.groupby("Machine failure")[
    sensor_columns
].mean()

print(average_values)

# ----------------------------------------------------------
# 12. FAILURE RATE BY PRODUCT TYPE
# ----------------------------------------------------------

failure_rate = df.groupby("Type")[
    "Machine failure"
].mean() * 100

print("\nFailure Rate by Product Type (%):")
print(failure_rate)

# ----------------------------------------------------------
# 13. SAVE EDA SUMMARY
# ----------------------------------------------------------

average_values.to_csv(
    "reports/average_sensor_values.csv"
)

failure_rate.to_csv(
    "reports/failure_rate_by_type.csv"
)

# ----------------------------------------------------------
# 14. COMPLETION MESSAGE
# ----------------------------------------------------------

print("\nEDA COMPLETED SUCCESSFULLY!")

print("\nAll graphs are saved inside:")
print("reports/figures/")

print("\nSummary files are saved inside:")
print("reports/")

print("\n========== END OF STEP 2 ==========\n")
