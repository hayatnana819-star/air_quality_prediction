"""Air Quality Prediction - Streamlit app.

Predicts PM2.5 (µg/m³) with the Least Squares model (scikit-learn
LinearRegression) trained in the project notebook.

The app only LOADS the saved model.pkl and scaler.pkl. It never trains a model
and never fits a new scaler on user inputs.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model.pkl"
SCALER_PATH = APP_DIR / "scaler.pkl"
METRICS_PATH = APP_DIR / "metrics.json"

# Same columns, same order as x_train in the notebook:
# x = data.drop(["pm25_ugm3", "station_id"], axis=1)
FEATURES = [
    "traffic_volume_k",
    "no2_ppb",
    "population_density",
    "industrial_index",
    "wind_speed_ms",
    "humidity_pct",
    "green_cover_pct",
    "temp_c",
]

# Allowed range = min/max of each feature in the cleaned training data
# (after the notebook's missing-value filling and IQR clipping).
# Default = median of the cleaned data.
FEATURE_SPECS = {
    "traffic_volume_k": {"label": "Traffic volume", "unit": "k",
                         "min": 7.65, "max": 82.45, "default": 44.9, "step": 0.1, "fmt": "%.2f"},
    "no2_ppb": {"label": "Nitrogen dioxide (NO₂)", "unit": "ppb",
                "min": 12.0, "max": 65.6, "default": 38.6, "step": 0.1, "fmt": "%.1f"},
    "population_density": {"label": "Population density", "unit": "dataset units",
                           "min": 775.0, "max": 5599.0, "default": 3190.0, "step": 10.0, "fmt": "%.0f"},
    "industrial_index": {"label": "Industrial index", "unit": "index",
                         "min": 1.95, "max": 98.35, "default": 50.0, "step": 0.1, "fmt": "%.2f"},
    "wind_speed_ms": {"label": "Wind speed", "unit": "m/s",
                      "min": 0.01, "max": 7.49, "default": 2.36, "step": 0.05, "fmt": "%.2f"},
    "humidity_pct": {"label": "Humidity", "unit": "%",
                     "min": 25.0, "max": 100.0, "default": 63.1, "step": 0.1, "fmt": "%.1f"},
    "green_cover_pct": {"label": "Green cover", "unit": "%",
                        "min": 1.0, "max": 56.5, "default": 28.0, "step": 0.1, "fmt": "%.1f"},
    "temp_c": {"label": "Temperature", "unit": "°C",
               "min": -2.95, "max": 39.05, "default": 18.2, "step": 0.1, "fmt": "%.2f"},
}

# Optional air-quality categories as (upper_bound_in_ug_m3, label), sorted ascending.
# Left empty on purpose: no reference thresholds were provided for this project,
# and the app does not invent official thresholds.
REFERENCE_THRESHOLDS: list[tuple[float, str]] = []


class ModelFilesError(Exception):
    """Raised when the saved model/scaler are missing or do not match the app."""


# --------------------------------------------------------------------------- #
# Core logic (no Streamlit calls, so it can be tested directly)
# --------------------------------------------------------------------------- #
def load_artifacts():
    """Load the saved model and scaler and check they match the training setup."""
    missing = [p.name for p in (MODEL_PATH, SCALER_PATH) if not p.exists()]
    if missing:
        raise ModelFilesError(
            f"Missing file(s): {', '.join(missing)}. Run the 'save model' cell from your "
            f"notebook, then place the files in the same folder as app.py ({APP_DIR})."
        )
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    except Exception as exc:  # corrupted file or incompatible scikit-learn version
        raise ModelFilesError(
            f"Could not load the saved files ({type(exc).__name__}: {exc}). Run the app in the "
            "same Python environment (same scikit-learn version) that saved them."
        ) from exc

    if not isinstance(model, LinearRegression):
        raise ModelFilesError(
            f"model.pkl contains {type(model).__name__}, but this app expects the Least Squares "
            "model (LinearRegression). Save model_ls from the notebook."
        )
    if not hasattr(scaler, "transform"):
        raise ModelFilesError("scaler.pkl does not contain a fitted scaler.")

    n_features = len(FEATURES)
    if getattr(model, "n_features_in_", None) != n_features:
        raise ModelFilesError(f"The model was not trained on {n_features} features.")
    if getattr(scaler, "n_features_in_", None) != n_features:
        raise ModelFilesError(f"The scaler was not fitted on {n_features} features.")

    # Preserve the exact training order: use the scaler's recorded column names if present.
    order = list(getattr(scaler, "feature_names_in_", FEATURES))
    if sorted(order) != sorted(FEATURES):
        raise ModelFilesError(
            f"The scaler was fitted on different columns than this app expects: {order}"
        )
    return model, scaler, order


def validate_inputs(values: dict) -> list[str]:
    """Return a list of error messages (empty list = all inputs valid)."""
    errors = []
    for name in FEATURES:
        spec = FEATURE_SPECS[name]
        value = values.get(name)
        valid_number = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
        if not valid_number:
            errors.append(f"{spec['label']}: enter a valid number.")
        elif not spec["min"] <= value <= spec["max"]:
            errors.append(
                f"{spec['label']} must be between {spec['min']} and {spec['max']} {spec['unit']} "
                "(the range the model was trained on)."
            )
    return errors


def predict_pm25(model, scaler, order: list[str], values: dict) -> float:
    """Scale the inputs with the saved scaler and predict with the saved model."""
    frame = pd.DataFrame([[values[name] for name in order]], columns=order)
    if not hasattr(scaler, "feature_names_in_"):
        frame = frame.to_numpy()
    scaled = scaler.transform(frame)  # transform only, never fit
    return float(model.predict(scaled)[0])


def interpret(value: float) -> str | None:
    """Return a category from REFERENCE_THRESHOLDS, or None if none were provided."""
    for upper_bound, label in REFERENCE_THRESHOLDS:
        if value <= upper_bound:
            return label
    return None


def load_metrics() -> dict | None:
    """Read metrics.json (written by the notebook's save cell), if it exists."""
    if not METRICS_PATH.exists():
        return None
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        return {
            "r2": float(data["r2"]),
            "rmse": float(data["rmse"]),
            "mae": float(data["mae"]),
            "mse": float(data["mse"]),
            "n_test": int(data["n_test"]),
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None


@st.cache_resource(show_spinner=False)
def get_artifacts():
    return load_artifacts()


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #
CSS = """
<style>
:root {
  --cream: #FBF6EC; --beige: #F1E7D3; --sand: #E6D5B8;
  --brown: #5B3A29; --brown-soft: #7A5640;
  --gold: #B8892B; --gold-light: #D9B563;
}
.stApp {
  background: linear-gradient(180deg, #FBF6EC 0%, #F4EAD6 100%);
  color: var(--brown);
  font-family: Georgia, 'Palatino Linotype', 'Book Antiqua', serif;
}
.block-container { max-width: 1100px; padding-top: 2rem; padding-bottom: 3rem; }
h1, h2, h3, h4, h5, label, p, li { color: var(--brown); }

.hero {
  background: linear-gradient(135deg, #4A2F20 0%, #6B4630 60%, #8A6240 100%);
  border: 1px solid var(--gold); border-radius: 18px;
  padding: 2.2rem 1.6rem; text-align: center; margin-bottom: 1.4rem;
  box-shadow: 0 10px 30px rgba(91, 58, 41, 0.25);
  animation: fadeUp 0.7s ease both;
}
.hero h1 { color: #F7EBCF; margin: 0; font-size: 2.4rem; letter-spacing: 0.5px; }
.hero .rule {
  width: 90px; height: 3px; margin: 0.8rem auto;
  background: linear-gradient(90deg, transparent, var(--gold-light), transparent);
}
.hero p { color: #E8D6AE; margin: 0; font-size: 1.05rem; font-style: italic; }

.section-title {
  color: var(--brown); font-size: 1.35rem; font-weight: 700; margin: 1.4rem 0 0.6rem 0;
  padding-bottom: 0.35rem; border-bottom: 2px solid var(--gold-light);
}

[data-testid="stVerticalBlockBorderWrapper"] {
  background: #FFFBF2; border-radius: 16px;
  border-color: var(--sand) !important;
  box-shadow: 0 4px 14px rgba(91, 58, 41, 0.08);
}
[data-testid="stNumberInput"] input { color: var(--brown); font-weight: 600; }

div.stButton > button {
  width: 100%; padding: 0.8rem 1rem; font-size: 1.1rem; font-weight: 700;
  letter-spacing: 0.4px; border-radius: 12px;
  background: linear-gradient(135deg, #C9A24B, #A67A22);
  color: #2E1C10; border: 1px solid #8C6516;
  box-shadow: 0 4px 12px rgba(166, 122, 34, 0.35);
  transition: transform 0.15s ease, box-shadow 0.15s ease;
}
div.stButton > button:hover {
  transform: translateY(-2px); color: #2E1C10; border-color: #8C6516;
  box-shadow: 0 8px 18px rgba(166, 122, 34, 0.45);
}
div.stButton > button:active { transform: translateY(0); }

.result {
  background: linear-gradient(135deg, #FFF9EA, #F3E4C1);
  border: 1px solid var(--gold); border-radius: 18px;
  padding: 1.6rem 1rem; text-align: center; margin-top: 1rem;
  box-shadow: 0 8px 24px rgba(184, 137, 43, 0.2);
  animation: fadeUp 0.6s ease both;
}
.result .label { color: var(--brown-soft); font-size: 1rem; letter-spacing: 1.5px; text-transform: uppercase; }
.result .value { color: var(--brown); font-size: 3.4rem; font-weight: 700; line-height: 1.15; }
.result .unit { color: var(--gold); font-size: 1.2rem; font-weight: 700; }
.result .category { margin-top: 0.7rem; color: var(--brown); font-size: 1.05rem; }

.note {
  background: var(--beige); border-left: 4px solid var(--gold);
  border-radius: 8px; padding: 0.8rem 1rem; margin-top: 0.9rem;
  color: var(--brown); font-size: 0.95rem;
}

@keyframes fadeUp { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: none; } }
@media (max-width: 640px) {
  .hero h1 { font-size: 1.7rem; }
  .result .value { font-size: 2.5rem; }
}
</style>
"""


# --------------------------------------------------------------------------- #
# UI sections
# --------------------------------------------------------------------------- #
def render_header() -> None:
    st.markdown(
        """
        <div class="hero">
          <h1>Air Quality Prediction</h1>
          <div class="rule"></div>
          <p>Machine Learning-Based PM2.5 Concentration Prediction</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_inputs() -> dict:
    st.markdown('<div class="section-title">1. Environmental inputs</div>', unsafe_allow_html=True)
    values = {}
    with st.container(border=True):
        columns = st.columns(2)
        for index, name in enumerate(FEATURES):
            spec = FEATURE_SPECS[name]
            with columns[index % 2]:
                values[name] = st.number_input(
                    f"{spec['label']} ({spec['unit']})",
                    min_value=spec["min"],
                    max_value=spec["max"],
                    value=spec["default"],
                    step=spec["step"],
                    format=spec["fmt"],
                    key=name,
                    help=f"Range in the training data: {spec['min']} to {spec['max']} {spec['unit']}. "
                         f"Default = median of the training data.",
                )
    return values


def render_result(last: dict) -> None:
    value = last["value"]
    category = interpret(value)
    category_html = (
        f'<div class="category">Reference category: <b>{html.escape(category)}</b></div>'
        if category
        else ""
    )
    st.markdown(
        f"""
        <div class="result">
          <div class="label">Predicted PM2.5 concentration</div>
          <div class="value">{value:.2f}</div>
          <div class="unit">µg/m³</div>
          {category_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
    if value < 0:
        st.warning(
            "The linear model produced a negative value for this combination of inputs. "
            "A concentration cannot be negative, so treat this estimate with caution."
        )
    if not REFERENCE_THRESHOLDS:
        st.markdown(
            '<div class="note">No reference air-quality thresholds were provided to this app, '
            "so no quality category is shown.</div>",
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="note"><b>Model estimate, not a measurement.</b> This value is predicted by a '
        "Machine Learning model from the inputs above. It is not an official air-quality "
        "measurement and must not be used on its own to decide whether air is safe or unsafe.</div>",
        unsafe_allow_html=True,
    )
    with st.expander("Inputs used for this prediction"):
        rows = [
            {"Feature": FEATURE_SPECS[n]["label"], "Value": last["inputs"][n],
             "Unit": FEATURE_SPECS[n]["unit"]}
            for n in FEATURES
        ]
        st.table(pd.DataFrame(rows))


def render_info() -> None:
    st.markdown('<div class="section-title">About PM2.5 and this model</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True):
            st.markdown("**What is PM2.5?**")
            st.write(
                "PM2.5 is particulate matter: airborne particles with a diameter of 2.5 micrometres "
                "or less. Particles this small can be breathed deep into the lungs. "
                "It is reported in micrograms per cubic metre (µg/m³)."
            )
    with col2:
        with st.container(border=True):
            st.markdown("**Why predict it?**")
            st.write(
                "Measuring PM2.5 needs monitoring equipment. A prediction from related "
                "environmental data can give a quick estimate where measurements are missing, "
                "and shows which factors are linked to PM2.5."
            )
    with col3:
        with st.container(border=True):
            st.markdown("**How does Machine Learning help?**")
            st.write(
                "A model learns the relationship between the inputs (traffic, NO₂, weather, "
                "etc.) and PM2.5 from historical data. Here it is Least Squares linear "
                "regression, so it estimates PM2.5 as a weighted sum of the scaled inputs."
            )

    with st.expander("Model details"):
        st.write(
            "**Model:** Least Squares (scikit-learn `LinearRegression`), trained on the "
            "standardized features. **Preprocessing:** `StandardScaler` fitted on the training "
            "set only. **Features (in training order):** " + ", ".join(f"`{n}`" for n in FEATURES) + "."
        )
        metrics = load_metrics()
        if metrics:
            st.write(
                f"**Held-out test performance** ({metrics['n_test']} samples, from the notebook): "
                f"R² = {metrics['r2']:.3f}, RMSE = {metrics['rmse']:.3f} µg/m³, "
                f"MAE = {metrics['mae']:.3f} µg/m³."
            )
        st.caption(
            "Inputs are limited to the range of the cleaned training data, because a linear model "
            "can be unreliable outside the values it was trained on."
        )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title="Air Quality Prediction", page_icon="🍃", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    render_header()

    try:
        model, scaler, order = get_artifacts()
    except ModelFilesError as exc:
        st.error(str(exc))
        st.stop()

    values = render_inputs()

    st.markdown('<div class="section-title">2. Prediction</div>', unsafe_allow_html=True)
    if st.button("Predict PM2.5"):
        errors = validate_inputs(values)
        if errors:
            for message in errors:
                st.error(message)
            st.session_state.pop("last_prediction", None)
        else:
            try:
                value = predict_pm25(model, scaler, order, values)
            except Exception as exc:  # show a clear message instead of a traceback
                st.error(f"Prediction failed: {type(exc).__name__}: {exc}")
            else:
                st.session_state["last_prediction"] = {"value": value, "inputs": dict(values)}

    last = st.session_state.get("last_prediction")
    if last:
        render_result(last)

    render_info()


if __name__ == "__main__":
    main()
