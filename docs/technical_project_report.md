# Intelligent Predictive Maintenance System Using Machine Learning and Explainable AI

## 1. Abstract

This project develops an intelligent predictive maintenance system using machine learning to identify potential machine failures from operating sensor measurements. It uses the AI4I 2020 Predictive Maintenance Dataset and compares multiple classification algorithms.

The system integrates data preprocessing, feature engineering, model evaluation, Explainable AI using SHAP, and an interactive Streamlit dashboard.

## 2. Problem Statement

Unexpected machine failures can interrupt industrial operations and increase maintenance costs. Traditional maintenance approaches may not identify potential failure conditions early enough.

This project explores how machine learning can use machine operating measurements to classify potential machine failures and provide interpretable predictions.

## 3. Project Objectives

- Develop a machine failure classification system.
- Compare multiple machine learning algorithms.
- Evaluate models using metrics suitable for imbalanced classification.
- Identify influential sensor features using SHAP.
- Develop an interactive dashboard for predictions and analytics.

## 4. Dataset Description

Dataset: AI4I 2020 Predictive Maintenance Dataset.

Target variable: Machine failure.

Input features:
- Machine Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

Identifiers and failure-mode columns are excluded from the predictor features to avoid data leakage.

The dataset contains approximately 3.4% machine failure records, making class imbalance an important consideration.

## 5. Data Preprocessing and Feature Engineering

The project includes data validation, missing-value handling, feature engineering, and preprocessing.

Two engineered features are:

1. Temperature Difference [K] = Process temperature − Air temperature
2. Estimated Power [W] = Torque × Rotational speed × 2π / 60

Numerical features are scaled, and categorical features are one-hot encoded. Preprocessing is fitted using training data to avoid data leakage.

Stratified data splitting is used to preserve class proportions.

## 6. Machine Learning Algorithms

Four classification algorithms are compared:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost

The algorithms are evaluated using accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC.

## 7. Model Evaluation

### Initial Model Comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 98.60% | 78.57% | 80.88% | 79.71% | 98.04% | 87.40% |
| Random Forest | 97.60% | 60.20% | 86.76% | 71.08% | 97.76% | 85.78% |
| Decision Tree | 95.30% | 40.85% | 85.29% | 55.24% | 91.99% | 79.34% |
| Logistic Regression | 85.85% | 17.72% | 86.76% | 29.43% | 93.40% | 46.59% |

### Validation-Based Model Selection

Random Forest achieved the highest validation PR-AUC of 0.828440 and ROC-AUC of 0.978680 among the four models.

It was selected for final evaluation.

### Final Model Evaluation

Selected model: Random Forest

| Metric | Result |
|---|---:|
| Threshold | 0.662595 |
| Accuracy | 98.65% |
| Precision | 82.54% |
| Recall | 76.47% |
| F1-score | 79.39% |
| ROC-AUC | 96.12% |
| PR-AUC | 83.79% |

These results are from the final model evaluation report.

## 8. Explainable AI Using SHAP

SHAP is integrated to explain the contribution of input features to model predictions.

The global feature importance report identifies the following leading features:

1. Torque — 0.028723
2. Rotational speed — 0.026912
3. Tool wear — 0.026765
4. Temperature Difference — 0.024435
5. Estimated Power — 0.022759

Mean absolute SHAP values indicate average contribution magnitude, not whether a feature increases or decreases failure probability.

SHAP also supports individual prediction explanations.

## 9. Interactive Dashboard

The application is developed using Streamlit and includes:

- Overview
- Sensor Analytics
- Failure Prediction
- Model Performance
- Explainable AI

The dashboard provides an interactive interface for exploring sensor measurements, model evaluation, predictions, and explanations.

## 10. Technology Stack

- Programming Language: Python
- Data Processing: Pandas, NumPy
- Machine Learning: Scikit-learn, XGBoost
- Explainable AI: SHAP
- Dashboard: Streamlit
- Visualization: Plotly, Matplotlib, Seaborn
- Model Persistence: Joblib
- Version Control: Git and GitHub

## 11. Deployment

The application is deployed using Streamlit Community Cloud.

Live Dashboard:
https://predictive-maintenance-ml-samruddhijoge.streamlit.app

GitHub Repository:
https://github.com/SamruddhiJoge/predictive-maintenance-ml

## 12. Limitations

- The AI4I dataset is synthetic and does not represent every real industrial environment.
- The model predicts machine failure classification rather than remaining useful life.
- The dataset does not provide a time-series degradation history for each machine.
- Model performance may change when applied to different machines or operating conditions.
- Predictions should be validated before being used in real maintenance decisions.

## 13. Future Scope

- Evaluate the model using real industrial sensor data.
- Explore time-series approaches when suitable sequential data is available.
- Investigate remaining useful life estimation using appropriate degradation datasets.
- Add monitoring for model performance and data drift.
- Explore integration with industrial IoT systems.

## 14. Conclusion

This project demonstrates an end-to-end machine learning workflow for machine failure classification. It combines multiple classification algorithms, evaluation metrics appropriate for imbalanced data, SHAP-based explainability, and an interactive Streamlit dashboard.

The final Random Forest model achieved 98.65% accuracy and 83.79% PR-AUC in the reported final evaluation. The project demonstrates how predictive modelling and explainability can work together to support data-informed maintenance decisions.