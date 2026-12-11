
# ==========================================================
# PREDICTIVE MAINTENANCE PROJECT
# STEP 7: EXPLAINABLE AI USING SHAP
# ==========================================================

import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

# ----------------------------------------------------------
# 1. CREATE FOLDERS
# ----------------------------------------------------------

os.makedirs("reports/figures", exist_ok=True)
os.makedirs("reports/shap", exist_ok=True)

sns.set_theme(style="whitegrid")

print("\n========== SHAP EXPLAINABILITY STARTED ==========\n")

# ----------------------------------------------------------
# 2. LOAD DATASET
# ----------------------------------------------------------

df = pd.read_csv("data/raw/ai4i2020.csv")

print("Dataset Shape:", df.shape)

# ----------------------------------------------------------
# 3. SELECT FEATURES AND TARGET
# ----------------------------------------------------------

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

# ----------------------------------------------------------
# 4. FEATURE ENGINEERING
# ----------------------------------------------------------

X["Temperature Difference [K]"] = (
    X["Process temperature [K]"]
    - X["Air temperature [K]"]
)

X["Estimated Power [W]"] = (
    X["Torque [Nm]"]
    * X["Rotational speed [rpm]"]
    * (2 * np.pi / 60)
)

print("\nFeature Engineering Completed!")

# ----------------------------------------------------------
# 5. RECREATE THE SAME DATA SPLIT AS STEP 6
# ----------------------------------------------------------

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("\nTraining Records:", len(X_train))
print("Validation Records:", len(X_val))
print("Testing Records:", len(X_test))

# ----------------------------------------------------------
# 6. LOAD TUNED MODEL
# ----------------------------------------------------------

model_path = "models/tuned_best_model.pkl"

if not os.path.exists(model_path):
    raise FileNotFoundError(
        "Tuned model not found. Run Step 6 first."
    )

tuned_model = joblib.load(model_path)

print("\nTuned Model Loaded Successfully!")

# ----------------------------------------------------------
# 7. EXTRACT PREPROCESSOR AND CLASSIFIER
# ----------------------------------------------------------

preprocessor = tuned_model.named_steps["preprocessor"]

classifier = tuned_model.named_steps["classifier"]

print("\nClassifier:", type(classifier).__name__)

# ----------------------------------------------------------
# 8. TRANSFORM TRAINING AND TEST DATA
# ----------------------------------------------------------

X_train_processed = preprocessor.transform(X_train)

X_test_processed = preprocessor.transform(X_test)

# Convert sparse matrices to dense arrays if necessary

if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

# Get transformed feature names

feature_names = preprocessor.get_feature_names_out()

print("\nProcessed Training Shape:", X_train_processed.shape)
print("Processed Testing Shape:", X_test_processed.shape)

print("\nTransformed Feature Names:")
print(feature_names)

# ----------------------------------------------------------
# 9. CREATE BACKGROUND DATA
# ----------------------------------------------------------

# SHAP uses background observations as a reference
# for explaining predictions.

rng = np.random.default_rng(42)

background_size = min(100, len(X_train_processed))

background_indices = rng.choice(
    len(X_train_processed),
    size=background_size,
    replace=False
)

background_data = X_train_processed[background_indices]

print("\nBackground Records:", background_size)

# ----------------------------------------------------------
# 10. SELECT TEST RECORDS FOR EXPLANATION
# ----------------------------------------------------------

explain_size = min(200, len(X_test_processed))

explain_data = X_test_processed[:explain_size]

print("Records Selected for Explanation:", explain_size)

# ----------------------------------------------------------
# 11. CREATE SHAP EXPLAINER
# ----------------------------------------------------------

print("\nCreating SHAP Explainer...")

explainer = shap.Explainer(
    classifier,
    background_data,
    feature_names=feature_names
)

# ----------------------------------------------------------
# 12. CALCULATE SHAP VALUES
# ----------------------------------------------------------

print("\nCalculating SHAP Values...")

shap_results = explainer(explain_data)

shap_values = np.asarray(shap_results.values)

base_values = np.asarray(shap_results.base_values)

# ----------------------------------------------------------
# 13. HANDLE BINARY CLASSIFICATION OUTPUT
# ----------------------------------------------------------

# Some SHAP versions/models return an extra output dimension
# for the two classes. We explain class 1: machine failure.

if shap_values.ndim == 3:

    shap_values = shap_values[:, :, 1]

if base_values.ndim == 2:

    base_values = base_values[:, 1]

print("\nSHAP Values Shape:", shap_values.shape)

# ----------------------------------------------------------
# 14. CREATE EXPLANATION OBJECT
# ----------------------------------------------------------

shap_explanation = shap.Explanation(
    values=shap_values,
    base_values=base_values,
    data=explain_data,
    feature_names=feature_names
)

# ----------------------------------------------------------
# 15. SHAP SUMMARY / BEESWARM PLOT
# ----------------------------------------------------------

print("\nGenerating SHAP Summary Plot...")

plt.figure(figsize=(10, 7))

shap.summary_plot(
    shap_explanation,
    show=False,
    max_display=15
)

plt.title("SHAP Summary Plot - Machine Failure")

plt.tight_layout()

plt.savefig(
    "reports/figures/11_shap_summary.png",
    bbox_inches="tight"
)

plt.close()

# ----------------------------------------------------------
# 16. SHAP FEATURE IMPORTANCE BAR PLOT
# ----------------------------------------------------------

print("\nGenerating SHAP Feature Importance Plot...")

plt.figure(figsize=(10, 7))

shap.summary_plot(
    shap_explanation,
    plot_type="bar",
    show=False,
    max_display=15
)

plt.title("SHAP Feature Importance")

plt.tight_layout()

plt.savefig(
    "reports/figures/12_shap_feature_importance.png",
    bbox_inches="tight"
)

plt.close()

# ----------------------------------------------------------
# 17. CALCULATE GLOBAL FEATURE IMPORTANCE
# ----------------------------------------------------------

importance_values = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({

    "Feature": feature_names,

    "Mean Absolute SHAP Value": importance_values

})

importance_df = importance_df.sort_values(
    by="Mean Absolute SHAP Value",
    ascending=False
)

print("\n========== SHAP FEATURE IMPORTANCE ==========\n")

print(importance_df.to_string(index=False))

importance_df.to_csv(
    "reports/shap/shap_feature_importance.csv",
    index=False
)

# ----------------------------------------------------------
# 18. INDIVIDUAL PREDICTION EXPLANATION
# ----------------------------------------------------------

# Select the first test record for explanation.

sample_index = 0

individual_explanation = shap.Explanation(
    values=shap_values[sample_index],
    base_values=base_values[sample_index],
    data=explain_data[sample_index],
    feature_names=feature_names
)

plt.figure(figsize=(10, 7))

shap.plots.waterfall(
    individual_explanation,
    max_display=15,
    show=False
)

plt.title("Individual Machine Failure Explanation")

plt.tight_layout()

plt.savefig(
    "reports/figures/13_shap_waterfall.png",
    bbox_inches="tight"
)

plt.close()

# ----------------------------------------------------------
# 19. DISPLAY INDIVIDUAL MACHINE PREDICTION
# ----------------------------------------------------------

original_sample = X_test.iloc[sample_index]

sample_probability = tuned_model.predict_proba(
    original_sample.to_frame().T
)[0, 1]

threshold_path = "models/tuned_best_threshold.pkl"

if os.path.exists(threshold_path):

    threshold = joblib.load(threshold_path)

else:

    threshold = 0.5

prediction = int(sample_probability >= threshold)

print("\n========== INDIVIDUAL PREDICTION ==========\n")

print("Machine Sensor Readings:")
print(original_sample)

print("\nFailure Probability:", round(sample_probability, 4))

print("Classification Threshold:", round(threshold, 4))

if prediction == 1:

    print("Prediction: MACHINE FAILURE RISK")

else:

    print("Prediction: NO FAILURE FLAGGED")

# ----------------------------------------------------------
# 20. SAVE INDIVIDUAL EXPLANATION DATA
# ----------------------------------------------------------

individual_df = pd.DataFrame({

    "Feature": feature_names,

    "Processed Value": explain_data[sample_index],

    "SHAP Value": shap_values[sample_index]

})

individual_df["Absolute SHAP Value"] = (
    individual_df["SHAP Value"].abs()
)

individual_df = individual_df.sort_values(
    by="Absolute SHAP Value",
    ascending=False
)

individual_df.to_csv(
    "reports/shap/individual_explanation.csv",
    index=False
)

# ----------------------------------------------------------
# 21. SAVE SUMMARY INFORMATION
# ----------------------------------------------------------

summary = pd.DataFrame([{

    "Model": type(classifier).__name__,

    "Explained Records": explain_size,

    "Background Records": background_size,

    "Failure Probability": sample_probability,

    "Classification Threshold": threshold,

    "Predicted Class": prediction

}])

summary.to_csv(
    "reports/shap/shap_summary_information.csv",
    index=False
)

# ----------------------------------------------------------
# 22. FINAL MESSAGE
# ----------------------------------------------------------

print("\n========== STEP 7 COMPLETED ==========")

print("\nGenerated Graphs:")

print("11_shap_summary.png")
print("12_shap_feature_importance.png")
print("13_shap_waterfall.png")

print("\nGenerated Reports:")

print("reports/shap/shap_feature_importance.csv")
print("reports/shap/individual_explanation.csv")
print("reports/shap/shap_summary_information.csv")

print("\n========== EXPLAINABLE AI FINISHED ==========\n")
