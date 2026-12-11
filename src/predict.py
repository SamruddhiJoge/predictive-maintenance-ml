
import os
import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "tuned_best_model.pkl"
)

THRESHOLD_PATH = os.path.join(
    BASE_DIR, "models", "tuned_best_threshold.pkl"
)

MODEL_NAME_PATH = os.path.join(
    BASE_DIR, "models", "tuned_best_model_name.pkl"
)


# --------------------------------------------------
# 2. Load trained model and threshold
# --------------------------------------------------

def load_model():
    """Load the tuned model and its prediction threshold."""

    required_files = [
        MODEL_PATH,
        THRESHOLD_PATH,
        MODEL_NAME_PATH
    ]

    for file_path in required_files:
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"Required model file not found: {file_path}"
            )

    model = joblib.load(MODEL_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH))
    model_name = joblib.load(MODEL_NAME_PATH)

    return model, threshold, model_name


# --------------------------------------------------
# 3. Validate sensor inputs
# --------------------------------------------------

def validate_input(sensor_data):
    """Validate the six original sensor input fields."""

    required_columns = [
        "Type",
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in sensor_data
    ]

    if missing_columns:
        raise ValueError(
            f"Missing input fields: {missing_columns}"
        )

    valid_types = ["L", "M", "H"]

    if sensor_data["Type"] not in valid_types:
        raise ValueError(
            "Type must be L, M, or H."
        )

    numeric_columns = required_columns[1:]

    for column in numeric_columns:
        try:
            value = float(sensor_data[column])
        except (TypeError, ValueError):
            raise ValueError(
                f"{column} must be a numeric value."
            )

        if not np.isfinite(value):
            raise ValueError(
                f"{column} must be a finite number."
            )

        if value < 0:
            raise ValueError(
                f"{column} cannot be negative."
            )

    if float(sensor_data["Air temperature [K]"]) <= 0:
        raise ValueError("Air temperature must be greater than zero.")

    if float(sensor_data["Process temperature [K]"]) <= 0:
        raise ValueError("Process temperature must be greater than zero.")

    if float(sensor_data["Rotational speed [rpm]"]) <= 0:
        raise ValueError("Rotational speed must be greater than zero.")

    return True


# --------------------------------------------------
# 4. Feature engineering
# --------------------------------------------------

def prepare_input(sensor_data):
    """Create the engineered features used during training."""

    df = pd.DataFrame([sensor_data])

    df["Temperature Difference [K]"] = (
        df["Process temperature [K]"]
        - df["Air temperature [K]"]
    )

    df["Estimated Power [W]"] = (
        df["Torque [Nm]"]
        * df["Rotational speed [rpm]"]
        * (2 * np.pi / 60)
    )

    return df


# --------------------------------------------------
# 5. Predict machine failure
# --------------------------------------------------

def predict_failure(sensor_data):
    """
    Predict machine failure using the tuned ML model.

    Returns:
        Dictionary containing prediction, score,
        risk category, threshold and model name.
    """

    validate_input(sensor_data)

    model, threshold, model_name = load_model()

    input_df = prepare_input(sensor_data)

    # Model-estimated failure probability
    failure_probability = float(
        model.predict_proba(input_df)[0][1]
    )

    # Apply the threshold selected during validation
    prediction = int(
        failure_probability >= threshold
    )

    if prediction == 1:
        risk_level = "High"
        result = "Potential Failure Detected"
    else:
        risk_level = "Low"
        result = "No Failure Flagged"

    return {
        "prediction": prediction,
        "failure_probability": round(
            failure_probability * 100, 2
        ),
        "risk_level": risk_level,
        "result": result,
        "threshold": round(threshold, 4),
        "model_name": str(model_name)
    }


# --------------------------------------------------
# 6. Run a sample prediction
# --------------------------------------------------

if __name__ == "__main__":

    sample_sensor_data = {
        "Type": "M",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 120
    }

    try:
        result = predict_failure(sample_sensor_data)

        print("\nMACHINE FAILURE PREDICTION")
        print("-" * 40)

        for key, value in result.items():
            print(f"{key}: {value}")

    except (ValueError, FileNotFoundError) as error:
        print(f"Prediction error: {error}")
