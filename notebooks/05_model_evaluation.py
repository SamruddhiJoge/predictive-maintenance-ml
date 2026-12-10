
# ==========================================================
# PREDICTIVE MAINTENANCE PROJECT
# STEP 5: MODEL EVALUATION AND PERFORMANCE ANALYSIS
# ==========================================================

import os
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve
)

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ----------------------------------------------------------
# 1. CREATE FOLDERS
# ----------------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)

sns.set_theme(style="whitegrid")

print("\n========== MODEL EVALUATION STARTED ==========\n")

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
# 5. TRAIN / VALIDATION / TEST SPLIT
# ----------------------------------------------------------

# First separate the final test set (20%)

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Split remaining 80% into training (60%) and validation (20%)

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
# 6. DEFINE FEATURES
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

# ----------------------------------------------------------
# 7. CREATE PREPROCESSING PIPELINE
# ----------------------------------------------------------

numerical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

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
# 8. CALCULATE CLASS WEIGHT
# ----------------------------------------------------------

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nNormal Records:", negative_count)
print("Failure Records:", positive_count)
print("Class Weight:", round(scale_pos_weight, 2))

# ----------------------------------------------------------
# 9. DEFINE MODELS
# ----------------------------------------------------------

models = {

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}

# ----------------------------------------------------------
# 10. TRAIN MODELS AND EVALUATE ON VALIDATION DATA
# ----------------------------------------------------------

trained_models = {}
validation_results = {}
validation_probabilities = {}

for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    y_val_probability = pipeline.predict_proba(X_val)[:, 1]

    validation_ap = average_precision_score(
        y_val,
        y_val_probability
    )

    validation_roc_auc = roc_auc_score(
        y_val,
        y_val_probability
    )

    trained_models[name] = pipeline
    validation_probabilities[name] = y_val_probability

    validation_results[name] = {
        "Validation PR AUC": validation_ap,
        "Validation ROC AUC": validation_roc_auc
    }

    print("Validation PR AUC:", round(validation_ap, 4))
    print("Validation ROC AUC:", round(validation_roc_auc, 4))

# ----------------------------------------------------------
# 11. CREATE VALIDATION COMPARISON TABLE
# ----------------------------------------------------------

validation_df = pd.DataFrame(
    validation_results
).T

validation_df = validation_df.sort_values(
    by="Validation PR AUC",
    ascending=False
)

print("\n========== VALIDATION MODEL COMPARISON ==========\n")
print(validation_df)

validation_df.to_csv(
    "reports/validation_model_comparison.csv"
)

# ----------------------------------------------------------
# 12. SELECT BEST MODEL USING VALIDATION PR AUC
# ----------------------------------------------------------

best_model_name = validation_df.index[0]

best_model = trained_models[best_model_name]

best_val_probability = validation_probabilities[
    best_model_name
]

print("\nSelected Model:", best_model_name)

# ----------------------------------------------------------
# 13. FIND BEST CLASSIFICATION THRESHOLD
# ----------------------------------------------------------

precision_values, recall_values, thresholds = (
    precision_recall_curve(
        y_val,
        best_val_probability
    )
)

# Calculate F1 for each threshold

f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (
        precision_values[:-1]
        + recall_values[:-1]
        + 1e-10
    )
)

best_threshold_index = np.argmax(f1_values)

best_threshold = thresholds[best_threshold_index]

print("\nBest Validation Threshold:", round(best_threshold, 4))
print("Validation F1 Score:", round(f1_values[best_threshold_index], 4))

# ----------------------------------------------------------
# 14. FINAL TEST EVALUATION
# ----------------------------------------------------------

# The test set has not been used for model selection
# or threshold tuning.

y_test_probability = best_model.predict_proba(X_test)[:, 1]

y_test_prediction = (
    y_test_probability >= best_threshold
).astype(int)

# ----------------------------------------------------------
# 15. CALCULATE FINAL METRICS
# ----------------------------------------------------------

accuracy = accuracy_score(
    y_test,
    y_test_prediction
)

precision = precision_score(
    y_test,
    y_test_prediction,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_test_prediction,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_test_prediction,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    y_test_probability
)

pr_auc = average_precision_score(
    y_test,
    y_test_probability
)

print("\n========== FINAL TEST RESULTS ==========\n")

print("Selected Model:", best_model_name)
print("Threshold:", round(best_threshold, 4))
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC AUC:", round(roc_auc, 4))
print("PR AUC:", round(pr_auc, 4))

# ----------------------------------------------------------
# 16. CLASSIFICATION REPORT
# ----------------------------------------------------------

report = classification_report(
    y_test,
    y_test_prediction,
    target_names=[
        "No Failure",
        "Machine Failure"
    ],
    zero_division=0
)

print("\nClassification Report:\n")
print(report)

with open(
    "reports/classification_report.txt",
    "w"
) as file:

    file.write(report)

# ----------------------------------------------------------
# 17. CONFUSION MATRIX
# ----------------------------------------------------------

cm = confusion_matrix(
    y_test,
    y_test_prediction
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Failure", "Failure"],
    yticklabels=["No Failure", "Failure"]
)

plt.title("Confusion Matrix - Best Model")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

plt.savefig(
    "reports/figures/07_confusion_matrix.png"
)

plt.show()

# ----------------------------------------------------------
# 18. ROC CURVE
# ----------------------------------------------------------

fpr, tpr, roc_thresholds = roc_curve(
    y_test,
    y_test_probability
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"{best_model_name} (AUC = {roc_auc:.3f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend()
plt.tight_layout()

plt.savefig(
    "reports/figures/08_roc_curve.png"
)

plt.show()

# ----------------------------------------------------------
# 19. PRECISION-RECALL CURVE
# ----------------------------------------------------------

pr_precision, pr_recall, pr_thresholds = (
    precision_recall_curve(
        y_test,
        y_test_probability
    )
)

plt.figure(figsize=(8, 6))

plt.plot(
    pr_recall,
    pr_precision,
    label=f"{best_model_name} (AP = {pr_auc:.3f})"
)

plt.title("Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")

plt.legend()
plt.tight_layout()

plt.savefig(
    "reports/figures/09_precision_recall_curve.png"
)

plt.show()

# ----------------------------------------------------------
# 20. PRECISION, RECALL AND F1 COMPARISON
# ----------------------------------------------------------

comparison_metrics = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Score": [accuracy, precision, recall, f1]
})

plt.figure(figsize=(9, 5))

sns.barplot(
    data=comparison_metrics,
    x="Metric",
    y="Score"
)

plt.title("Final Model Performance")
plt.ylim(0, 1)

plt.tight_layout()

plt.savefig(
    "reports/figures/10_model_performance.png"
)

plt.show()

# ----------------------------------------------------------
# 21. SAVE FINAL EVALUATION RESULTS
# ----------------------------------------------------------

final_results = pd.DataFrame([{
    "Model": best_model_name,
    "Threshold": best_threshold,
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC AUC": roc_auc,
    "PR AUC": pr_auc
}])

final_results.to_csv(
    "reports/final_model_evaluation.csv",
    index=False
)

# ----------------------------------------------------------
# 22. SAVE BEST MODEL AND THRESHOLD
# ----------------------------------------------------------

joblib.dump(
    best_model,
    "models/final_best_model.pkl"
)

joblib.dump(
    best_threshold,
    "models/best_threshold.pkl"
)

joblib.dump(
    best_model_name,
    "models/final_best_model_name.pkl"
)

# ----------------------------------------------------------
# 23. FINAL MESSAGE
# ----------------------------------------------------------

print("\n========== STEP 5 COMPLETED ==========")

print("\nBest Model:", best_model_name)

print("\nSaved Files:")
print("models/final_best_model.pkl")
print("models/best_threshold.pkl")
print("models/final_best_model_name.pkl")

print("\nReports:")
print("reports/validation_model_comparison.csv")
print("reports/final_model_evaluation.csv")
print("reports/classification_report.txt")

print("\nGraphs saved inside reports/figures/")

print("\n========== MODEL EVALUATION FINISHED ==========\n")
