
# ==========================================================
# PREDICTIVE MAINTENANCE PROJECT
# STEP 4: MACHINE LEARNING MODEL TRAINING
# ==========================================================

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier

# ----------------------------------------------------------
# 1. CREATE REQUIRED FOLDERS
# ----------------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

print("\n========== MODEL TRAINING STARTED ==========\n")

# ----------------------------------------------------------
# 2. LOAD ORIGINAL DATASET
# ----------------------------------------------------------

df = pd.read_csv("data/raw/ai4i2020.csv")

print("Original Dataset Shape:", df.shape)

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

print("Features:", X.columns.tolist())

# ----------------------------------------------------------
# 5. TRAINING AND TEST SPLIT
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# ----------------------------------------------------------
# 6. LOAD PREPROCESSOR
# ----------------------------------------------------------

preprocessor = joblib.load("models/preprocessor.pkl")

print("\nPreprocessor Loaded Successfully!")

# ----------------------------------------------------------
# 7. CALCULATE CLASS IMBALANCE WEIGHT
# ----------------------------------------------------------

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

scale_pos_weight = negative_count / positive_count

print("\nNormal Machine Records:", negative_count)
print("Failure Records:", positive_count)
print("Positive Class Weight:", scale_pos_weight)

# ----------------------------------------------------------
# 8. DEFINE MACHINE LEARNING MODELS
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
# 9. TRAIN AND EVALUATE MODELS
# ----------------------------------------------------------

results = []

trained_models = {}

for model_name, model in models.items():

    print("\n------------------------------------------")
    print("Training:", model_name)
    print("------------------------------------------")

    # Combine preprocessing and model into one pipeline

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ]
    )

    # Train model

    pipeline.fit(X_train, y_train)

    # Generate predictions

    y_pred = pipeline.predict(X_test)

    # Generate probability scores

    y_probability = pipeline.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test, y_probability
    )

    pr_auc = average_precision_score(
        y_test, y_probability
    )

    # Store results

    results.append({

        "Model": model_name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1,

        "ROC AUC": roc_auc,

        "PR AUC": pr_auc

    })

    trained_models[model_name] = pipeline

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(roc_auc, 4))
    print("PR AUC:", round(pr_auc, 4))

    # Save individual model

    safe_name = model_name.lower().replace(" ", "_")

    joblib.dump(
        pipeline,
        f"models/{safe_name}.pkl"
    )

    print("Model Saved:", f"models/{safe_name}.pkl")

# ----------------------------------------------------------
# 10. CREATE MODEL COMPARISON TABLE
# ----------------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="PR AUC",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========\n")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# ----------------------------------------------------------
# 11. SAVE MODEL COMPARISON RESULTS
# ----------------------------------------------------------

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nModel Comparison Saved:")
print("reports/model_comparison.csv")

# ----------------------------------------------------------
# 12. SELECT BEST MODEL BASED ON PR AUC
# ----------------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    "models/best_model.pkl"
)

print("\nBest Model:", best_model_name)

print("Best Model Saved:")
print("models/best_model.pkl")

# ----------------------------------------------------------
# 13. SAVE MODEL NAME
# ----------------------------------------------------------

joblib.dump(
    best_model_name,
    "models/best_model_name.pkl"
)

# ----------------------------------------------------------
# 14. FINAL MESSAGE
# ----------------------------------------------------------

print("\n========== MODEL TRAINING COMPLETED ==========")

print("\nTrained Models:")

for name in trained_models:
    print("-", name)

print("\nAll models saved inside models/")

print("\nModel comparison saved inside reports/")

print("\n========== STEP 4 COMPLETED SUCCESSFULLY ==========\n")
