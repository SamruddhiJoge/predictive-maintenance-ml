import sys

import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    page_icon="⚙️",
    layout="wide"
)


# --------------------------------------------------
# 2. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "ai4i2020.csv"


# --------------------------------------------------
# 3. Load original dataset
# --------------------------------------------------

@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    # Remove accidental spaces in column names
    data.columns = data.columns.str.strip()

    return data


try:
    df = load_dataset()

except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# --------------------------------------------------
# 4. Validate required columns
# --------------------------------------------------

required_columns = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()


# --------------------------------------------------
# 5. Dashboard heading
# --------------------------------------------------

st.title("⚙️ Intelligent Predictive Maintenance System")

st.markdown(
    """
    Explore machine sensor readings, identify failure patterns,
    and understand machine performance using Machine Learning
    and Explainable AI.
    """
)

st.divider()


# --------------------------------------------------
# 6. Sidebar
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Sensor Analytics",
        "Failure Prediction",
        "Model Performance",
        "Explainable AI"
    ]
)

st.sidebar.divider()

st.sidebar.caption("Dataset Information")

st.sidebar.write("**Dataset:** AI4I 2020")
st.sidebar.write(f"**Records:** {len(df):,}")
st.sidebar.write(f"**Features:** {len(df.columns)}")


# --------------------------------------------------
# 7. Overview page
# --------------------------------------------------

if page == "Overview":

    st.header("System Overview")

    total_machines = len(df)

    failure_count = int(df["Machine failure"].sum())

    normal_count = total_machines - failure_count

    failure_rate = (
        failure_count / total_machines * 100
        if total_machines > 0 else 0
    )

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Records",
        f"{total_machines:,}"
    )

    col2.metric(
        "Normal Records",
        f"{normal_count:,}"
    )

    col3.metric(
        "Failure Records",
        f"{failure_count:,}"
    )

    col4.metric(
        "Failure Rate",
        f"{failure_rate:.2f}%"
    )

    st.divider()

    # --------------------------------------------------
    # Failure distribution
    # --------------------------------------------------

    st.subheader("Machine Failure Distribution")

    failure_data = pd.DataFrame({
        "Status": ["Normal", "Failure"],
        "Count": [normal_count, failure_count]
    })

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            failure_data,
            names="Status",
            values="Count",
            title="Normal vs Failure Records",
            hole=0.45
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.bar(
            failure_data,
            x="Status",
            y="Count",
            color="Status",
            title="Failure Count Comparison",
            text="Count"
        )

        fig.update_layout(
            xaxis_title="Machine Status",
            yaxis_title="Number of Records",
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # --------------------------------------------------
    # Failure distribution by machine type
    # --------------------------------------------------

    st.subheader("Failure Distribution by Machine Type")

    type_data = (
        df.groupby("Type")["Machine failure"]
        .agg(["count", "sum"])
        .reset_index()
    )

    type_data.columns = [
        "Machine Type",
        "Total Records",
        "Failure Records"
    ]

    type_data["Normal Records"] = (
        type_data["Total Records"]
        - type_data["Failure Records"]
    )

    type_data["Failure Rate (%)"] = (
        type_data["Failure Records"]
        / type_data["Total Records"] * 100
    )

    fig = px.bar(
        type_data,
        x="Machine Type",
        y=["Normal Records", "Failure Records"],
        title="Normal and Failure Records by Machine Type",
        barmode="group"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        type_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------
    # Sensor statistics
    # --------------------------------------------------

    st.subheader("Average Sensor Readings")

    sensor_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    sensor_averages = (
        df[sensor_columns]
        .mean()
        .reset_index()
    )

    sensor_averages.columns = [
        "Sensor",
        "Average Value"
    ]

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            sensor_averages,
            x="Sensor",
            y="Average Value",
            title="Average Sensor Values",
            text_auto=".2f"
        )

        fig.update_layout(
            xaxis_title="Sensor",
            yaxis_title="Average Value",
            xaxis_tickangle=-30
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.markdown("### Sensor Summary")

        st.dataframe(
            sensor_averages,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    # --------------------------------------------------
    # Dataset preview
    # --------------------------------------------------

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    st.success(
        "Overview dashboard loaded successfully!"
    )



# --------------------------------------------------
# 8. Sensor Analytics Page
# --------------------------------------------------

elif page == "Sensor Analytics":

    st.header("Sensor Analytics")

    st.markdown(
        """
        Explore machine sensor behaviour through interactive
        visualizations, statistical summaries, and failure comparisons.
        """
    )

    st.divider()

    # --------------------------------------------------
    # Sensor selection
    # --------------------------------------------------

    sensor_columns = [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]

    selected_sensor = st.selectbox(
        "Select Sensor",
        sensor_columns
    )

    # --------------------------------------------------
    # Failure status filter
    # --------------------------------------------------

    status_filter = st.selectbox(
        "Select Machine Status",
        ["All", "Normal", "Failure"]
    )

    filtered_df = df.copy()

    if status_filter == "Normal":
        filtered_df = filtered_df[
            filtered_df["Machine failure"] == 0
        ]

    elif status_filter == "Failure":
        filtered_df = filtered_df[
            filtered_df["Machine failure"] == 1
        ]

    st.write(
        f"Showing {len(filtered_df):,} records"
    )

    st.divider()

    # --------------------------------------------------
    # Sensor distribution
    # --------------------------------------------------

    st.subheader("Sensor Distribution")

    fig = px.histogram(
        filtered_df,
        x=selected_sensor,
        color="Machine failure",
        nbins=40,
        marginal="box",
        title=f"Distribution of {selected_sensor}",
        labels={
            "Machine failure": "Failure Status"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------
    # Normal vs failure comparison
    # --------------------------------------------------

    st.subheader("Normal vs Failure Comparison")

    comparison_data = (
        df.groupby("Machine failure")[selected_sensor]
        .agg(["mean", "median", "std", "min", "max"])
        .reset_index()
    )

    comparison_data["Machine failure"] = (
        comparison_data["Machine failure"]
        .map({
            0: "Normal",
            1: "Failure"
        })
    )

    comparison_data.columns = [
        "Machine Status",
        "Mean",
        "Median",
        "Standard Deviation",
        "Minimum",
        "Maximum"
    ]

    col1, col2 = st.columns(2)

    with col1:

        fig = px.box(
            df,
            x="Machine failure",
            y=selected_sensor,
            color="Machine failure",
            title=f"{selected_sensor}: Normal vs Failure",
            labels={
                "Machine failure": "Machine Status"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.violin(
            df,
            x="Machine failure",
            y=selected_sensor,
            color="Machine failure",
            box=True,
            title=f"Sensor Behaviour: {selected_sensor}",
            labels={
                "Machine failure": "Machine Status"
            }
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.dataframe(
        comparison_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------
    # Sensor correlation analysis
    # --------------------------------------------------

    st.subheader("Sensor Correlation Analysis")

    correlation_data = df[sensor_columns].corr()

    fig = px.imshow(
        correlation_data,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Correlation Between Machine Sensors"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------
    # Sensor relationship analysis
    # --------------------------------------------------

    st.subheader("Relationship Between Sensors")

    col1, col2 = st.columns(2)

    with col1:

        x_sensor = st.selectbox(
            "Select X-axis Sensor",
            sensor_columns,
            index=0
        )

    with col2:

        y_sensor = st.selectbox(
            "Select Y-axis Sensor",
            sensor_columns,
            index=3
        )

    fig = px.scatter(
        df,
        x=x_sensor,
        y=y_sensor,
        color="Machine failure",
        opacity=0.65,
        title=f"{x_sensor} vs {y_sensor}",
        labels={
            "Machine failure": "Failure Status"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------------------
    # Machine type analysis
    # --------------------------------------------------

    st.subheader("Sensor Analysis by Machine Type")

    selected_type = st.selectbox(
        "Select Machine Type",
        sorted(df["Type"].dropna().unique())
    )

    type_filtered_df = df[
        df["Type"] == selected_type
    ]

    fig = px.histogram(
        type_filtered_df,
        x=selected_sensor,
        color="Machine failure",
        nbins=30,
        title=f"{selected_sensor} Distribution for Type {selected_type}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "Sensor Analytics page loaded successfully!"
    )




# --------------------------------------------------
# 9. Failure Prediction Page
# --------------------------------------------------

elif page == "Failure Prediction":

    from src.predict import predict_failure

    st.header("Machine Failure Prediction")

    st.markdown(
        """
        Enter machine sensor readings below to estimate
        the possibility of machine failure using the
        trained Machine Learning model.
        """
    )

    st.divider()

    # --------------------------------------------------
    # Sensor input form
    # --------------------------------------------------

    st.subheader("Enter Machine Sensor Readings")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            machine_type = st.selectbox(
                "Machine Type",
                ["L", "M", "H"],
                index=1,
                help="L = Low, M = Medium, H = High"
            )

            air_temperature = st.number_input(
                "Air Temperature (K)",
                min_value=250.0,
                max_value=350.0,
                value=300.0,
                step=0.1
            )

            process_temperature = st.number_input(
                "Process Temperature (K)",
                min_value=250.0,
                max_value=400.0,
                value=310.0,
                step=0.1
            )

        with col2:

            rotational_speed = st.number_input(
                "Rotational Speed (rpm)",
                min_value=1,
                max_value=5000,
                value=1500
            )

            torque = st.number_input(
                "Torque (Nm)",
                min_value=0.0,
                max_value=100.0,
                value=40.0,
                step=0.1
            )

            tool_wear = st.number_input(
                "Tool Wear (min)",
                min_value=0,
                max_value=300,
                value=120
            )

        submitted = st.form_submit_button(
            "Predict Machine Failure",
            use_container_width=True
        )

    # --------------------------------------------------
    # Prediction processing
    # --------------------------------------------------

    if submitted:

        if process_temperature < air_temperature:

            st.error(
                "Process temperature should not be lower "
                "than air temperature for this input."
            )

        else:

            sensor_data = {
                "Type": machine_type,
                "Air temperature [K]": air_temperature,
                "Process temperature [K]": process_temperature,
                "Rotational speed [rpm]": rotational_speed,
                "Torque [Nm]": torque,
                "Tool wear [min]": tool_wear
            }

            try:

                with st.spinner("Analyzing machine sensor readings..."):

                    result = predict_failure(sensor_data)

                st.divider()

                st.subheader("Prediction Results")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Failure Score",
                    f"{result['failure_probability']:.2f}%"
                )

                col2.metric(
                    "Predicted Status",
                    "Failure" if result["prediction"] == 1 else "Normal"
                )

                col3.metric(
                    "Risk Level",
                    result["risk_level"]
                )

                # Prediction message
                if result["prediction"] == 1:

                    st.error(
                        "Potential Failure Detected. "
                        "The model has flagged this input for further inspection."
                    )

                else:

                    st.success(
                        "No Failure Flagged. "
                        "The model did not flag this input at the selected threshold."
                    )

                # --------------------------------------------------
                # Failure probability visualization
                # --------------------------------------------------

                st.subheader("Model-Estimated Failure Score")

                probability_data = pd.DataFrame({
                    "Status": [
                        "Failure",
                        "No Failure"
                    ],
                    "Score (%)": [
                        result["failure_probability"],
                        100 - result["failure_probability"]
                    ]
                })

                fig = px.bar(
                    probability_data,
                    x="Status",
                    y="Score (%)",
                    color="Status",
                    text_auto=".2f",
                    title="Model-Estimated Scores"
                )

                fig.update_layout(
                    yaxis_range=[0, 100],
                    showlegend=False
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # --------------------------------------------------
                # Model information
                # --------------------------------------------------

                with st.expander("Model Information"):

                    st.write(
                        f"**Model:** {result['model_name']}"
                    )

                    st.write(
                        f"**Decision Threshold:** {result['threshold']}"
                    )

                    st.write(
                        "**Prediction Method:** "
                        "Probability threshold selected using validation data."
                    )

                # --------------------------------------------------
                # Input summary
                # --------------------------------------------------

                with st.expander("View Entered Sensor Readings"):

                    input_df = pd.DataFrame(
                        [sensor_data]
                    )

                    st.dataframe(
                        input_df,
                        use_container_width=True,
                        hide_index=True
                    )

                st.info(
                    "This is a model-based estimate using the "
                    "AI4I 2020 dataset. It is not a live machine "
                    "monitoring system or a guarantee of machine condition."
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )




# --------------------------------------------------
# 10. Model Performance Page
# --------------------------------------------------

elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.markdown(
        """
        Compare different machine learning algorithms and
        evaluate the final tuned model using classification metrics.
        """
    )

    st.divider()

    reports_dir = BASE_DIR / "reports"

    comparison_path = reports_dir / "model_comparison.csv"
    final_path = reports_dir / "final_model_evaluation.csv"

    # --------------------------------------------------
    # 1. Check report files
    # --------------------------------------------------

    if not comparison_path.exists():

        st.error("model_comparison.csv was not found.")

        st.stop()

    if not final_path.exists():

        st.error("final_model_evaluation.csv was not found.")

        st.stop()

    # --------------------------------------------------
    # 2. Load reports
    # --------------------------------------------------

    comparison_df = pd.read_csv(comparison_path)

    final_df = pd.read_csv(final_path)

    # Remove unwanted index columns
    comparison_df = comparison_df.loc[
        :,
        ~comparison_df.columns.str.startswith("Unnamed")
    ]

    final_df = final_df.loc[
        :,
        ~final_df.columns.str.startswith("Unnamed")
    ]

    # --------------------------------------------------
    # 3. Clean metric values
    # --------------------------------------------------

    comparison_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC",
        "PR AUC"
    ]

    final_metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC AUC",
        "PR AUC"
    ]

    for column in comparison_metrics:

        if column in comparison_df.columns:

            comparison_df[column] = pd.to_numeric(
                comparison_df[column],
                errors="coerce"
            )

    for column in final_metrics + ["Threshold"]:

        if column in final_df.columns:

            final_df[column] = pd.to_numeric(
                final_df[column],
                errors="coerce"
            )

    # --------------------------------------------------
    # 4. Final tuned model performance
    # --------------------------------------------------

    st.subheader("Final Tuned Model Performance")

    if final_df.empty:

        st.warning("Final model evaluation report is empty.")

    else:

        final_result = final_df.iloc[0]

        st.write(
            f"**Selected Model:** {final_result['Model']}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Accuracy",
            f"{final_result['Accuracy']:.4f}"
        )

        col2.metric(
            "Precision",
            f"{final_result['Precision']:.4f}"
        )

        col3.metric(
            "Recall",
            f"{final_result['Recall']:.4f}"
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "F1 Score",
            f"{final_result['F1 Score']:.4f}"
        )

        col5.metric(
            "ROC AUC",
            f"{final_result['ROC AUC']:.4f}"
        )

        col6.metric(
            "PR AUC",
            f"{final_result['PR AUC']:.4f}"
        )

        if "Threshold" in final_df.columns:

            st.info(
                f"Classification Threshold: "
                f"{final_result['Threshold']:.4f}"
            )

    st.divider()

    # --------------------------------------------------
    # 5. Four-model comparison
    # --------------------------------------------------

    st.subheader("Comparison of Machine Learning Models")

    st.caption(
        "These results are from the initial model comparison report."
    )

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # 6. Select metric for comparison
    # --------------------------------------------------

    st.subheader("Model Comparison Visualization")

    available_metrics = [
        metric for metric in comparison_metrics
        if metric in comparison_df.columns
    ]

    if available_metrics:

        selected_metric = st.selectbox(
            "Select Evaluation Metric",
            available_metrics,
            index=(
                available_metrics.index("PR AUC")
                if "PR AUC" in available_metrics
                else 0
            )
        )

        chart_data = comparison_df[
            ["Model", selected_metric]
        ].dropna()

        fig = px.bar(
            chart_data,
            x="Model",
            y=selected_metric,
            color="Model",
            text_auto=".4f",
            title=f"Model Comparison - {selected_metric}"
        )

        fig.update_layout(
            xaxis_title="Machine Learning Algorithm",
            yaxis_title=selected_metric,
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.warning("No comparison metrics are available.")

    st.divider()

    # --------------------------------------------------
    # 7. Compare all metrics
    # --------------------------------------------------

    st.subheader("Overall Model Performance")

    if available_metrics:

        melted_df = comparison_df[
            ["Model"] + available_metrics
        ].melt(
            id_vars="Model",
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            melted_df,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            title="Performance Across Evaluation Metrics"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    # --------------------------------------------------
    # 8. Explain evaluation metrics
    # --------------------------------------------------

    st.subheader("Understanding Evaluation Metrics")

    metric_information = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC AUC",
            "PR AUC"
        ],

        "Meaning": [
            "Overall proportion of correct predictions.",
            "How many predicted failures were actual failures.",
            "How many actual failures were detected.",
            "Balance between precision and recall.",
            "Ability to distinguish between the two classes.",
            "Precision-recall performance, useful for rare failures."
        ]
    })

    st.dataframe(
        metric_information,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "PR AUC is particularly important in this project because "
        "machine failure records are relatively rare. The final "
        "evaluation metrics above belong to the selected tuned model."
    )

    st.success(
        "Model Performance dashboard loaded successfully!"
    )



# --------------------------------------------------
# 11. Explainable AI Page
# --------------------------------------------------

elif page == "Explainable AI":

    st.header("Explainable AI - SHAP Analysis")

    st.markdown(
        """
        Understand how different machine sensor features
        influence the machine failure prediction model.

        SHAP (SHapley Additive exPlanations) helps explain
        the contribution of individual features to model predictions.
        """
    )

    st.divider()

    reports_dir = BASE_DIR / "reports"

    shap_dir = reports_dir / "shap"

    figures_dir = reports_dir / "figures"

    # --------------------------------------------------
    # 1. Load SHAP reports
    # --------------------------------------------------

    importance_path = (
        shap_dir / "shap_feature_importance.csv"
    )

    individual_path = (
        shap_dir / "individual_explanation.csv"
    )

    summary_info_path = (
        shap_dir / "shap_summary_information.csv"
    )

    if not importance_path.exists():

        st.error(
            "SHAP feature importance report not found. "
            "Please run Step 7 first."
        )

        st.stop()

    importance_df = pd.read_csv(importance_path)

    individual_df = None

    if individual_path.exists():

        individual_df = pd.read_csv(individual_path)

    # --------------------------------------------------
    # 2. SHAP summary information
    # --------------------------------------------------

    st.subheader("SHAP Analysis Overview")

    if summary_info_path.exists():

        summary_info = pd.read_csv(summary_info_path)

        if not summary_info.empty:

            info = summary_info.iloc[0]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Explained Records",
                int(info["Explained Records"])
            )

            col2.metric(
                "Background Records",
                int(info["Background Records"])
            )

            col3.metric(
                "Classification Threshold",
                f"{info['Classification Threshold']:.4f}"
            )

            st.write(
                f"**Model:** {info['Model']}"
            )

    st.divider()

    # --------------------------------------------------
    # 3. Global Feature Importance
    # --------------------------------------------------

    st.subheader("Feature Importance")

    st.write(
        """
        This chart shows the average absolute SHAP value
        for each feature. A higher value indicates that the
        feature has a greater influence on model predictions.
        """
    )

    if (
        "Feature" in importance_df.columns
        and "Mean Absolute SHAP Value" in importance_df.columns
    ):

        importance_df[
            "Mean Absolute SHAP Value"
        ] = pd.to_numeric(
            importance_df["Mean Absolute SHAP Value"],
            errors="coerce"
        )

        importance_df = importance_df.dropna(
            subset=["Mean Absolute SHAP Value"]
        )

        importance_df = importance_df.sort_values(
            "Mean Absolute SHAP Value",
            ascending=True
        )

        fig = px.bar(
            importance_df,
            x="Mean Absolute SHAP Value",
            y="Feature",
            orientation="h",
            color="Mean Absolute SHAP Value",
            title="Global SHAP Feature Importance",
            text_auto=".4f"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.warning(
            "Expected SHAP feature importance columns were not found."
        )

    st.divider()

    # --------------------------------------------------
    # 4. SHAP Summary Plot
    # --------------------------------------------------

    st.subheader("SHAP Summary Plot")

    st.write(
        """
        The summary plot shows how feature values influence
        predictions across the explained dataset.
        """
    )

    summary_plot_path = (
        figures_dir / "11_shap_summary.png"
    )

    if summary_plot_path.exists():

        st.image(
            str(summary_plot_path),
            caption="SHAP Summary Plot",
            use_container_width=True
        )

    else:

        st.warning(
            "SHAP summary image not found. "
            "Check reports/figures/11_shap_summary.png."
        )

    st.divider()

    # --------------------------------------------------
    # 5. Individual Prediction Explanation
    # --------------------------------------------------

    st.subheader("Individual Prediction Explanation")

    st.write(
        """
        This section explains how individual features contributed
        to one selected prediction.
        """
    )

    if individual_df is not None and not individual_df.empty:

        required_columns = [
            "Feature",
            "Processed Value",
            "SHAP Value",
            "Absolute SHAP Value"
        ]

        if all(
            column in individual_df.columns
            for column in required_columns
        ):

            individual_df["SHAP Value"] = pd.to_numeric(
                individual_df["SHAP Value"],
                errors="coerce"
            )

            individual_df["Absolute SHAP Value"] = pd.to_numeric(
                individual_df["Absolute SHAP Value"],
                errors="coerce"
            )

            individual_df = individual_df.dropna(
                subset=["SHAP Value"]
            )

            individual_df = individual_df.sort_values(
                "Absolute SHAP Value",
                ascending=True
            )

            fig = px.bar(
                individual_df,
                x="SHAP Value",
                y="Feature",
                orientation="h",
                color="SHAP Value",
                color_continuous_midpoint=0,
                title="Individual Prediction - SHAP Contributions",
                hover_data=[
                    "Processed Value",
                    "Absolute SHAP Value"
                ]
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("Individual Feature Contributions")

            st.dataframe(
                individual_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "The individual explanation report has unexpected columns."
            )

    else:

        st.warning(
            "Individual SHAP explanation report is unavailable."
        )

    # --------------------------------------------------
    # 6. SHAP Waterfall Plot
    # --------------------------------------------------

    st.divider()

    st.subheader("SHAP Waterfall Explanation")

    st.write(
        """
        A waterfall plot explains how individual feature
        contributions move a prediction away from or toward
        the model's baseline prediction.
        """
    )

    waterfall_path = (
        figures_dir / "13_shap_waterfall.png"
    )

    if waterfall_path.exists():

        st.image(
            str(waterfall_path),
            caption="SHAP Waterfall Plot",
            use_container_width=True
        )

    else:

        st.warning(
            "SHAP waterfall image not found."
        )

    st.divider()

    # --------------------------------------------------
    # 7. Interpretation
    # --------------------------------------------------

    st.subheader("How to Interpret SHAP Values")

    interpretation_df = pd.DataFrame({
        "SHAP Value": [
            "Positive",
            "Negative",
            "Near Zero"
        ],

        "Interpretation": [
            "Pushes the model prediction toward machine failure.",
            "Pushes the model prediction away from machine failure.",
            "Has relatively little influence on that prediction."
        ]
    })

    st.dataframe(
        interpretation_df,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        """
        Important: SHAP explains the behavior of the trained
        machine learning model. It identifies influential
        patterns in the dataset but does not prove that a
        particular sensor feature causes machine failure.
        """
    )

    st.success(
        "Explainable AI dashboard loaded successfully!"
    )
