
# ==========================================================
# PREDICTIVE MAINTENANCE PROJECT
# STEP 6: HYPERPARAMETER TUNING
# ==========================================================

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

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
    precision_recall_curve
)

from xgboost import XGBClassifier

# ----------------------------------------------------------
# 1. CREATE FOLDERS
# ----------------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

print("\n========== HYPERPARAMETER TUNING STARTED ==========\n")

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
# 6. LOAD BEST MODEL SELECTED IN STEP 5
# ----------------------------------------------------------

validation_file = "reports/validation_model_comparison.csv"

if not os.path.exists(validation_file):
    raise FileNotFoundError(
        "Run Step 5 first. "
        "validation_model_comparison.csv was not found."
    )

validation_results = pd.read_csv(
    validation_file,
    index_col=0
)

best_model_name = validation_results[
    "Validation PR AUC"
].idxmax()

print("\nBest Model Selected From Step 5:")
print(best_model_name)

# ----------------------------------------------------------
# 7. DEFINE PREPROCESSING PIPELINE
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

print("\nClass Weight:", round(scale_pos_weight, 2))

# ----------------------------------------------------------
# 9. DEFINE ALL FOUR MODELS
# ----------------------------------------------------------

models = {

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        class_weight="balanced",
        random_state=42,
        n_jobs=1
    ),

    "XGBoost": XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    )
}

# ----------------------------------------------------------
# 10. DEFINE HYPERPARAMETER SEARCH SPACES
# ----------------------------------------------------------

parameter_spaces = {

    "Logistic Regression": {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__solver": ["lbfgs"],
        "classifier__class_weight": ["balanced"]
    },

    "Decision Tree": {
        "classifier__max_depth": [4, 6, 8, 10, 12, None],
        "classifier__min_samples_split": [2, 5, 10, 20],
        "classifier__min_samples_leaf": [1, 2, 5, 10],
        "classifier__criterion": ["gini", "entropy"],
        "classifier__class_weight": ["balanced"]
    },

    "Random Forest": {
        "classifier__n_estimators": [100, 200, 300, 400],
        "classifier__max_depth": [6, 8, 10, 12, None],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4],
        "classifier__max_features": ["sqrt", "log2"],
        "classifier__class_weight": ["balanced"]
    },

    "XGBoost": {
        "classifier__n_estimators": [100, 200, 300, 400],
        "classifier__max_depth": [3, 4, 5, 6],
        "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "classifier__min_child_weight": [1, 3, 5],
        "classifier__scale_pos_weight": [
            scale_pos_weight * 0.8,
            scale_pos_weight,
            scale_pos_weight * 1.2
        ]
    }
}

# ----------------------------------------------------------
# 11. CREATE BASELINE MODEL
# ----------------------------------------------------------

baseline_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", models[best_model_name])
    ]
)

baseline_model.fit(X_train, y_train)

baseline_probability = baseline_model.predict_proba(
    X_val
)[:, 1]

baseline_pr_auc = average_precision_score(
    y_val,
    baseline_probability
)

print("\nBaseline Validation PR AUC:")
print(round(baseline_pr_auc, 4))

# ----------------------------------------------------------
# 12. CREATE CROSS-VALIDATION STRATEGY
# ----------------------------------------------------------

cv_strategy = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

# ----------------------------------------------------------
# 13. RANDOMIZED SEARCH CV
# ----------------------------------------------------------

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", models[best_model_name])
    ]
)

random_search = RandomizedSearchCV(

    estimator=pipeline,

    param_distributions=parameter_spaces[
        best_model_name
    ],

    n_iter=15,

    scoring="average_precision",

    cv=cv_strategy,

    random_state=42,

    n_jobs=-1,

    verbose=2,

    refit=True

)

print("\nStarting RandomizedSearchCV...")
print("Selected Model:", best_model_name)

random_search.fit(X_train, y_train)

# ----------------------------------------------------------
# 14. DISPLAY BEST PARAMETERS
# ----------------------------------------------------------

print("\n========== BEST HYPERPARAMETERS ==========\n")

print(random_search.best_params_)

print("\nBest Cross-Validation PR AUC:")
print(round(random_search.best_score_, 4))

# ----------------------------------------------------------
# 15. GET TUNED MODEL
# ----------------------------------------------------------

tuned_model = random_search.best_estimator_

# ----------------------------------------------------------
# 16. VALIDATION PERFORMANCE
# ----------------------------------------------------------

tuned_val_probability = tuned_model.predict_proba(
    X_val
)[:, 1]

tuned_val_pr_auc = average_precision_score(
    y_val,
    tuned_val_probability
)

print("\n========== VALIDATION COMPARISON ==========\n")

print("Baseline PR AUC:", round(baseline_pr_auc, 4))
print("Tuned PR AUC:", round(tuned_val_pr_auc, 4))

# ----------------------------------------------------------
# 17. FIND BEST THRESHOLD USING VALIDATION DATA
# ----------------------------------------------------------

precision_values, recall_values, thresholds = (
    precision_recall_curve(
        y_val,
        tuned_val_probability
    )
)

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

print("\nSelected Threshold:", round(best_threshold, 4))
print("Validation F1:", round(f1_values[best_threshold_index], 4))

# ----------------------------------------------------------
# 18. FINAL TEST EVALUATION
# ----------------------------------------------------------

# The test data is used only for final evaluation.

test_probability = tuned_model.predict_proba(
    X_test
)[:, 1]

test_prediction = (
    test_probability >= best_threshold
).astype(int)

accuracy = accuracy_score(
    y_test,
    test_prediction
)

precision = precision_score(
    y_test,
    test_prediction,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_prediction,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_prediction,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_test,
    test_probability
)

pr_auc = average_precision_score(
    y_test,
    test_probability
)

print("\n========== FINAL TEST PERFORMANCE ==========\n")

print("Model:", best_model_name)
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("ROC AUC:", round(roc_auc, 4))
print("PR AUC:", round(pr_auc, 4))

# ----------------------------------------------------------
# 19. SAVE TUNING RESULTS
# ----------------------------------------------------------

tuning_results = pd.DataFrame([{

    "Model": best_model_name,

    "Baseline Validation PR AUC": baseline_pr_auc,

    "Tuned Validation PR AUC": tuned_val_pr_auc,

    "Best CV PR AUC": random_search.best_score_,

    "Threshold": best_threshold,

    "Test Accuracy": accuracy,

    "Test Precision": precision,

    "Test Recall": recall,

    "Test F1": f1,

    "Test ROC AUC": roc_auc,

    "Test PR AUC": pr_auc

}])

tuning_results.to_csv(
    "reports/hyperparameter_tuning_results.csv",
    index=False
)

# ----------------------------------------------------------
# 20. SAVE BEST PARAMETERS
# ----------------------------------------------------------

best_parameters = pd.DataFrame(
    list(random_search.best_params_.items()),
    columns=["Parameter", "Best Value"]
)

best_parameters.to_csv(
    "reports/best_hyperparameters.csv",
    index=False
)

# ----------------------------------------------------------
# 21. SAVE FINAL TUNED MODEL
# ----------------------------------------------------------

joblib.dump(
    tuned_model,
    "models/tuned_best_model.pkl"
)

joblib.dump(
    best_threshold,
    "models/tuned_best_threshold.pkl"
)

joblib.dump(
    best_model_name,
    "models/tuned_best_model_name.pkl"
)

# ----------------------------------------------------------
# 22. FINAL SUMMARY
# ----------------------------------------------------------

print("\n========== STEP 6 COMPLETED ==========")

print("\nSelected Model:", best_model_name)

print("\nBest Parameters:")
print(random_search.best_params_)

print("\nSaved Model:")
print("models/tuned_best_model.pkl")

print("\nSaved Threshold:")
print("models/tuned_best_threshold.pkl")

print("\nReports:")
print("reports/hyperparameter_tuning_results.csv")
print("reports/best_hyperparameters.csv")

print("\n========== HYPERPARAMETER TUNING FINISHED ==========\n")

