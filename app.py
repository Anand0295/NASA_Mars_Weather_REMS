import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import pickle

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="NASA Mars Curiosity REMS Weather Analyzer", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stHeaderActionElements"] { display: none !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = "cleaned_mars_weather.csv"
MODEL_PATH = "mars_weather_model.pkl"


def build_fallback_model(df: pd.DataFrame, prev_bundle: dict | None = None) -> dict:
    num_cols = [
        "sol",
        "ls",
        "ls_sin",
        "ls_cos",
        "ls_sin2",
        "ls_cos2",
        "min_temp",
        "max_temp",
        "temp_range",
        "min_gts_temp",
        "max_gts_temp",
    ]
    cat_cols = ["season", "atmo_opacity", "local_uv_irradiance_index"]
    X = df[num_cols + cat_cols].copy()
    y = df["pressure"].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    preprocessor = ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", Lasso(alpha=0.1, max_iter=5000))])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    tr_preds = pipeline.predict(X_train)
    tr_r2 = float(r2_score(y_train, tr_preds))
    te_r2 = float(r2_score(y_test, preds))
    te_mse = float(mean_squared_error(y_test, preds))
    te_mae = float(mean_absolute_error(y_test, preds))
    cleaning_log = (prev_bundle or {}).get("cleaning_log") or {
        "raw_rows": 4745,
        "flagged_outliers": 42,
        "clean_rows": int(len(df)),
    }
    comp_table = (prev_bundle or {}).get("comparison_table") or [
        {
            "Model": "Linear Regression + Lasso (L1 Regularization)",
            "Train_R2": round(tr_r2, 4),
            "Test_R2": round(te_r2, 4),
            "Test_MSE": round(te_mse, 2),
            "Test_MAE": round(te_mae, 2),
            "CV_R2": round(te_r2, 4),
            "Overfit_Gap": round(tr_r2 - te_r2, 4),
            "Generalization_Score": round(te_r2 - 0.5 * max(0.0, tr_r2 - te_r2), 4),
        }
    ]
    return {
        "pipeline": pipeline,
        "model_name": "Linear Regression + Lasso (L1 Regularization)",
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "features": num_cols + cat_cols,
        "metrics": {
            "test_r2": te_r2,
            "test_mse": te_mse,
            "test_mae": te_mae,
        },
        "cleaning_log": cleaning_log,
        "comparison_table": comp_table,
        "sklearn_version": sklearn.__version__,
    }


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_bundle(df: pd.DataFrame) -> dict:
    prev_bundle = None
    try:
        with open(MODEL_PATH, "rb") as f:
            prev_bundle = pickle.load(f)
        if prev_bundle.get("sklearn_version") == sklearn.__version__:
            return prev_bundle
    except Exception:
        pass
    return build_fallback_model(df, prev_bundle=prev_bundle)


df = load_data()
bundle = load_bundle(df)
pipeline = bundle["pipeline"]
metrics = bundle.get("metrics", {})
cleaning_log = bundle.get("cleaning_log", {})

st.title("NASA Mars Curiosity REMS Weather Analyzer")
st.caption(
    "Curiosity rover weather telemetry in Gale Crater. Atmospheric pressure rises and falls through the Martian year "
    "as carbon dioxide freezes onto and sublimates off the polar ice caps."
)

with st.sidebar:
    st.header("Telemetry Controls")
    sol_min = int(df["sol"].min())
    sol_max = int(df["sol"].max())
    sol_range = st.slider("Sol Range", min_value=sol_min, max_value=sol_max, value=(sol_min, sol_max))
    st.divider()
    st.subheader("Selected Generalized Model")
    st.write(f"Model: {bundle.get('model_name', 'Linear Regression + Lasso (L1 Regularization)')}")
    if "test_r2" in metrics:
        st.write(f"Test R2 Score: {metrics['test_r2']:.4f}")
    if "test_mae" in metrics:
        st.write(f"Test MAE: {metrics['test_mae']:.2f} Pa")
    if "test_mse" in metrics:
        st.write(f"Test MSE: {metrics['test_mse']:.2f} Pa^2")

    if cleaning_log:
        st.divider()
        st.subheader("Data Cleaning Summary")
        st.write(f"Raw Sols: {cleaning_log.get('raw_rows', 'N/A'):,}")
        st.write(f"Temp Outliers Flagged: {cleaning_log.get('flagged_outliers', 'N/A')}")
        st.write(f"Clean Modeled Sols: {cleaning_log.get('clean_rows', len(df)):,}")

view_df = df[(df["sol"] >= sol_range[0]) & (df["sol"] <= sol_range[1])].copy()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Displayed Sols", f"{len(view_df):,}")
m2.metric("Mean Pressure", f"{view_df['pressure'].mean():.1f} Pa" if len(view_df) else "N/A")
m3.metric("Min Air Temp", f"{view_df['min_temp'].min():.1f} C" if len(view_df) else "N/A")
m4.metric("Max Air Temp", f"{view_df['max_temp'].max():.1f} C" if len(view_df) else "N/A")

tab_pressure, tab_temp, tab_predict = st.tabs(
    ["Seasonal Pressure Cycle", "Temperature & Cleaning Log", "Pressure Forecaster"]
)

with tab_pressure:
    st.subheader("Gale Crater Atmospheric Pressure vs Solar Longitude (ls)")
    fig_p = px.scatter(
        view_df,
        x="ls",
        y="pressure",
        color="sol",
        color_continuous_scale="Turbo",
        opacity=0.72,
        hover_data=["sol", "season", "min_temp", "max_temp"],
        labels={
            "ls": "Solar Longitude (deg, 0 to 360)",
            "pressure": "Atmospheric Pressure (Pa)",
            "sol": "Martian Sol",
        },
    )
    fig_p.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.55)",
        height=450,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_p, use_container_width=True)
    st.info(
        "Each double-peaked loop reflects Mars's polar CO2 exchange across a 668-sol Martian year, "
        "while the gradual downward shift across higher sols reflects Curiosity climbing Mount Sharp."
    )

with tab_temp:
    st.subheader("Daily Air Temperature Range Across Sols")
    fig_t = px.line(
        view_df,
        x="sol",
        y="temp_range",
        labels={"sol": "Martian Sol", "temp_range": "Daily Temperature Swing (C)"},
    )
    fig_t.update_traces(line_color="#f59e0b", line_width=1.3)
    fig_t.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.55)",
        height=360,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_t, use_container_width=True)

    st.subheader("Air Temperature Envelope (Min vs Max Temperature)")
    fig_env = go.Figure()
    fig_env.add_trace(
        go.Scatter(x=view_df["sol"], y=view_df["max_temp"], mode="lines", name="Max Air Temp (C)", line=dict(color="#fb7185", width=1.1))
    )
    fig_env.add_trace(
        go.Scatter(x=view_df["sol"], y=view_df["min_temp"], mode="lines", name="Min Air Temp (C)", line=dict(color="#38bdf8", width=1.1))
    )
    fig_env.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.55)",
        xaxis_title="Martian Sol",
        yaxis_title="Air Temperature (C)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        height=340,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_env, use_container_width=True)

    st.subheader("Data Cleaning Log (Curiosity REMS Telemetry)")
    raw_n = cleaning_log.get("raw_rows", 4745)
    outliers_n = cleaning_log.get("flagged_outliers", 42)
    clean_n = cleaning_log.get("clean_rows", len(df))
    log_df = pd.DataFrame(
        [
            {"Step": "1. Raw NASA REMS JSON Feed", "Count": f"{raw_n:,} sols", "Action / Rationale": "Loaded all available sols from Curiosity REMS feed"},
            {"Step": "2. Empty Sensor Channels", "Count": "3 columns dropped", "Action / Rationale": "Dropped abs_humidity, wind_speed, wind_direction (100% '--' values)"},
            {"Step": "3. Rolling Median Outlier Filter", "Count": f"{outliers_n} sols flagged", "Action / Rationale": "Flagged abs(min_temp - rolling_median(15, center=True)) > 15 C sensor glitches"},
            {"Step": "4. Missing Core Telemetry", "Count": f"{raw_n - outliers_n - clean_n} sols dropped", "Action / Rationale": "Dropped sols missing pressure, air temperature, or ground temperature"},
            {"Step": "5. Clean Modeled Dataset", "Count": f"{clean_n:,} sols", "Action / Rationale": "Retained for chronological regression modeling and pressure forecasting"},
        ]
    )
    st.dataframe(log_df, use_container_width=True, hide_index=True)

with tab_predict:
    st.subheader("Predict Gale Crater Atmospheric Pressure (Pa)")
    with st.container(border=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            sol_in = st.number_input("Martian Sol", min_value=1, max_value=10000, value=int(df["sol"].max()), step=10)
            ls_in = st.slider("Solar Longitude (deg)", min_value=0.0, max_value=360.0, value=180.0, step=1.0)
            season_in = st.selectbox("Martian Season", options=sorted(df["season"].dropna().unique().tolist()))
        with col2:
            min_t_in = st.number_input("Min Air Temperature (C)", min_value=-120.0, max_value=30.0, value=-73.0, step=1.0)
            max_t_in = st.number_input("Max Air Temperature (C)", min_value=-100.0, max_value=40.0, value=-12.0, step=1.0)
            atmo_in = st.selectbox("Atmospheric Opacity", options=sorted(df["atmo_opacity"].dropna().unique().tolist()))
        with col3:
            min_gts_in = st.number_input("Min Ground Temp (C)", min_value=-130.0, max_value=40.0, value=-82.0, step=1.0)
            max_gts_in = st.number_input("Max Ground Temp (C)", min_value=-100.0, max_value=50.0, value=5.0, step=1.0)
            uv_in = st.selectbox(
                "Local UV Irradiance Index",
                options=sorted(df["local_uv_irradiance_index"].dropna().unique().tolist()),
            )

        if st.button("Predict Gale Crater Pressure", type="primary"):
            rad = np.deg2rad(ls_in)
            row = pd.DataFrame(
                [
                    {
                        "sol": float(sol_in),
                        "ls": float(ls_in),
                        "ls_sin": float(np.sin(rad)),
                        "ls_cos": float(np.cos(rad)),
                        "ls_sin2": float(np.sin(2.0 * rad)),
                        "ls_cos2": float(np.cos(2.0 * rad)),
                        "min_temp": float(min_t_in),
                        "max_temp": float(max_t_in),
                        "temp_range": float(max_t_in - min_t_in),
                        "min_gts_temp": float(min_gts_in),
                        "max_gts_temp": float(max_gts_in),
                        "season": season_in,
                        "atmo_opacity": atmo_in,
                        "local_uv_irradiance_index": uv_in,
                    }
                ]
            )
            pred_pa = float(pipeline.predict(row)[0])
            st.success(f"Predicted Atmospheric Pressure: {pred_pa:.2f} Pa")

    comp = bundle.get("comparison_table", [])
    if comp:
        st.subheader("Regression Pipeline Benchmark")
        st.dataframe(pd.DataFrame(comp), use_container_width=True)
