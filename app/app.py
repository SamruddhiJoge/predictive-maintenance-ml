
import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path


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
    "Select Page",
    ["Overview"]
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
