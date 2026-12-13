# Project Architecture and Workflow

## 1. Project Overview

The Intelligent Predictive Maintenance System uses machine learning to predict potential machine failures based on operating sensor measurements.

The application combines predictive modelling, interactive visualizations and Explainable AI to help users understand model predictions.

## 2. Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset.

The target variable is `Machine failure`.

The input features include:
- Machine type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

## 3. Data Processing

The dataset undergoes data validation, cleaning, feature engineering and preprocessing.

Additional features:
- Temperature Difference = Process Temperature − Air Temperature
- Estimated Power = Torque × Rotational Speed × 2π / 60

Numerical features are scaled and categorical features are encoded.

## 4. Model Development

Four machine learning algorithms are trained and compared:
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

Model performance is compared using appropriate classification metrics, including PR-AUC, ROC-AUC, precision, recall and F1-score.

## 5. Model Evaluation

The selected model is evaluated on the held-out test dataset. Threshold tuning is used to support the classification decision.

## 6. Explainable AI

SHAP is used to interpret model predictions and understand how input features contribute to the model output.

## 7. Dashboard and Deployment

The Streamlit dashboard provides:
- Overview
- Sensor Analytics
- Failure Prediction
- Model Performance
- Explainable AI

The application is deployed using Streamlit Community Cloud.

## 8. Technology Stack

Python, Pandas, NumPy, Scikit-learn, XGBoost, Streamlit, SHAP, Plotly, Matplotlib and Joblib.