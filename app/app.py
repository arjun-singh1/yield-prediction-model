"""Pre-harvest yield forecasting demo."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/forecast/pipeline.joblib"
st.set_page_config(page_title="Crop Yield Forecast", layout="wide")
st.title("Crop Yield Forecast")
st.write("Estimate state-level yield using crop, season, state, year and planned area.")
if not MODEL.exists():
    st.error("Model artifact missing. Run python src/forecast.py data/raw/crop_yield.csv first.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL)

model = load_model()
prep = model.steps[0][1]
encoder = prep.named_transformers_["cat"]
if hasattr(encoder, "named_steps"):
    encoder = encoder.named_steps["encode"]
crop, season, state = [st.selectbox(label, list(values)) for label, values in
                       zip(["Crop", "Season", "State"], encoder.categories_)]
year = st.number_input("Crop year", min_value=1997, max_value=2100, value=2020)
area = st.number_input("Planned cultivated area (dataset units)", min_value=0.01, value=1000.0)
if year > 2020:
    st.warning("Years beyond 2020 are outside the evaluated historical period.")
if st.button("Predict yield"):
    row = pd.DataFrame([dict(Crop=crop, Season=season, State=state, Crop_Year=year, Area=area)])
    st.metric("Estimated yield (dataset units)", f"{model.predict(row)[0]:.3f}")
    st.caption("Historical statistical estimate, not a field-level agronomic forecast.")
report = ROOT / "models/forecast/metrics.json"
if report.exists():
    st.subheader("Historical evaluation")
    st.json(json.loads(report.read_text()))
