"""
app.py — Premium Streamlit demo app for Crop Yield Prediction.

Features a dark-themed UI with glassmorphism cards, custom typography,
animated metrics, interactive Plotly charts, and a polished layout.
"""

import os
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PROCESSED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "crop_yield_cleaned.csv")


# ---------------------------------------------------------------------------
# Custom CSS — premium dark theme with glassmorphism
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

/* ── Global Theme ── */
:root {
    --bg-primary: #0a0e1a;
    --bg-secondary: #111827;
    --bg-card: rgba(17, 24, 39, 0.7);
    --border-glass: rgba(255, 255, 255, 0.06);
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
    --accent-green: #10b981;
    --accent-green-glow: rgba(16, 185, 129, 0.25);
    --accent-blue: #3b82f6;
    --accent-purple: #8b5cf6;
    --accent-amber: #f59e0b;
    --gradient-primary: linear-gradient(135deg, #10b981 0%, #3b82f6 50%, #8b5cf6 100%);
    --gradient-card: linear-gradient(135deg, rgba(16, 185, 129, 0.08) 0%, rgba(59, 130, 246, 0.05) 100%);
    --shadow-glow: 0 0 40px rgba(16, 185, 129, 0.1);
}

/* ── Base ── */
.stApp {
    background: var(--bg-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text-primary) !important;
}

.stApp > header {
    background: transparent !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%) !important;
    border-right: 1px solid var(--border-glass) !important;
}

section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown label,
section[data-testid="stSidebar"] label {
    color: var(--text-secondary) !important;
    font-family: 'Inter', sans-serif !important;
}

section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stNumberInput label {
    color: var(--text-secondary) !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.02em;
    text-transform: uppercase;
}

/* ── Buttons ── */
.stButton > button {
    background: var(--gradient-primary) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 0.75rem 2rem !important;
    letter-spacing: 0.03em;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: 0 4px 15px rgba(16, 185, 129, 0.3) !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(16, 185, 129, 0.45) !important;
}

.stButton > button:active {
    transform: translateY(0px) !important;
}

/* ── Glass Cards ── */
.glass-card {
    background: var(--bg-card);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--border-glass);
    border-radius: 20px;
    padding: 2rem;
    margin-bottom: 1.5rem;
    box-shadow: var(--shadow-glow);
    transition: all 0.3s ease;
}

.glass-card:hover {
    border-color: rgba(16, 185, 129, 0.15);
    box-shadow: 0 0 50px rgba(16, 185, 129, 0.12);
}

/* ── Hero Banner ── */
.hero-banner {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, rgba(59, 130, 246, 0.08) 50%, rgba(139, 92, 246, 0.06) 100%);
    border: 1px solid rgba(16, 185, 129, 0.15);
    border-radius: 24px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}

.hero-banner::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 30% 50%, rgba(16, 185, 129, 0.08) 0%, transparent 50%);
    animation: pulse-glow 6s ease-in-out infinite;
}

@keyframes pulse-glow {
    0%, 100% { opacity: 0.5; transform: scale(1); }
    50% { opacity: 1; transform: scale(1.05); }
}

.hero-title {
    font-family: 'Inter', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
    background: var(--gradient-primary);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
    position: relative;
    z-index: 1;
    letter-spacing: -0.02em;
}

.hero-subtitle {
    font-family: 'Inter', sans-serif;
    font-size: 1rem;
    color: var(--text-secondary);
    position: relative;
    z-index: 1;
    line-height: 1.6;
}

/* ── Metric Card ── */
.metric-card {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(16, 185, 129, 0.05) 100%);
    border: 1px solid rgba(16, 185, 129, 0.2);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    animation: fadeInUp 0.6s ease-out;
}

.metric-card::after {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: var(--gradient-primary);
    border-radius: 20px 20px 0 0;
}

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(20px); }
    to { opacity: 1; transform: translateY(0); }
}

.metric-label {
    font-family: 'Inter', sans-serif;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 0.5rem;
}

.metric-value {
    font-family: 'Inter', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    background: var(--gradient-primary);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.1;
}

.metric-unit {
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
    color: var(--text-secondary);
    margin-top: 0.5rem;
}

/* ── Context Badge ── */
.context-badge {
    display: inline-block;
    background: rgba(59, 130, 246, 0.12);
    border: 1px solid rgba(59, 130, 246, 0.2);
    border-radius: 10px;
    padding: 0.75rem 1.25rem;
    margin-top: 1rem;
    font-size: 0.9rem;
    color: var(--text-secondary);
}

.context-badge strong {
    color: var(--accent-blue);
}

/* ── Section Header ── */
.section-header {
    font-family: 'Inter', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.section-header .icon {
    font-size: 1.3rem;
}

/* ── Divider ── */
.styled-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--border-glass), rgba(16, 185, 129, 0.15), var(--border-glass), transparent);
    margin: 2rem 0;
    border: none;
}

/* ── Info Placeholder ── */
.info-placeholder {
    background: rgba(59, 130, 246, 0.06);
    border: 1px dashed rgba(59, 130, 246, 0.2);
    border-radius: 16px;
    padding: 3rem 2rem;
    text-align: center;
    color: var(--text-muted);
    font-size: 1rem;
}

.info-placeholder .icon {
    font-size: 2.5rem;
    margin-bottom: 1rem;
    display: block;
}

/* ── Footer ── */
.premium-footer {
    text-align: center;
    color: var(--text-muted);
    font-size: 0.8rem;
    padding: 2rem 0 1rem;
    border-top: 1px solid var(--border-glass);
    margin-top: 3rem;
    letter-spacing: 0.03em;
}

/* ── Stats Row ── */
.stats-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin-top: 1rem;
}

.stat-item {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid var(--border-glass);
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    transition: all 0.3s ease;
}

.stat-item:hover {
    background: rgba(16, 185, 129, 0.05);
    border-color: rgba(16, 185, 129, 0.12);
}

.stat-number {
    font-family: 'Inter', sans-serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--accent-green);
}

.stat-label {
    font-size: 0.75rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.25rem;
}

/* ── Sidebar Header ── */
.sidebar-brand {
    font-family: 'Inter', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    background: var(--gradient-primary);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.25rem;
    letter-spacing: -0.01em;
}

.sidebar-tagline {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-bottom: 1.5rem;
}

/* ── Input Sections ── */
.input-section-title {
    font-family: 'Inter', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.15em;
    margin: 1.25rem 0 0.5rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid var(--border-glass);
}

/* ── Hide default Streamlit elements ── */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton {display: none;}

/* ── Streamlit overrides for dark inputs ── */
.stSelectbox > div > div,
.stNumberInput > div > div > input,
.stTextInput > div > div > input {
    background-color: rgba(255, 255, 255, 0.05) !important;
    border-color: var(--border-glass) !important;
    color: var(--text-primary) !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
}

div[data-baseweb="select"] > div {
    background-color: rgba(255, 255, 255, 0.05) !important;
    border-color: var(--border-glass) !important;
    border-radius: 10px !important;
}

/* Plotly chart backgrounds */
.stPlotlyChart {
    border-radius: 16px;
    overflow: hidden;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
}

.stTabs [data-baseweb="tab"] {
    background-color: rgba(255, 255, 255, 0.03) !important;
    border-radius: 10px !important;
    border: 1px solid var(--border-glass) !important;
    color: var(--text-secondary) !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    padding: 0.5rem 1.25rem !important;
}

.stTabs [aria-selected="true"] {
    background-color: rgba(16, 185, 129, 0.12) !important;
    border-color: rgba(16, 185, 129, 0.3) !important;
    color: var(--accent-green) !important;
}
</style>
"""

# Plotly chart template (dark, minimal, premium)
PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#94a3b8"),
    title_font=dict(family="Inter, sans-serif", size=16, color="#f1f5f9"),
    margin=dict(l=40, r=20, t=50, b=40),
    xaxis=dict(
        gridcolor="rgba(255,255,255,0.04)",
        zerolinecolor="rgba(255,255,255,0.06)",
    ),
    yaxis=dict(
        gridcolor="rgba(255,255,255,0.04)",
        zerolinecolor="rgba(255,255,255,0.06)",
    ),
    hoverlabel=dict(
        bgcolor="#1e293b",
        bordercolor="rgba(16,185,129,0.3)",
        font=dict(family="Inter, sans-serif", color="#f1f5f9"),
    ),
)


# ---------------------------------------------------------------------------
# Data / Model loaders
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODELS_DIR, "label_encoders.pkl"))
    feature_cols = joblib.load(os.path.join(MODELS_DIR, "feature_cols.pkl"))
    return model, scaler, encoders, feature_cols


@st.cache_data
def load_data():
    return pd.read_csv(PROCESSED_DATA_PATH)


FEATURE_NAMES = [
    "Crop Year", "Crop", "Season", "State",
    "Annual Rainfall", "Area (log)", "Production (log)",
    "Fertilizer (log)", "Pesticide (log)",
]


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(
        page_title="CropCast - Yield Prediction",
        page_icon="https://em-content.zobj.net/source/twitter/408/sheaf-of-rice_1f33e.png",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Inject custom CSS
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Load resources
    model, scaler, encoders, feature_cols = load_model()
    df = load_data()

    # -------------------------------------------------------------------
    # SIDEBAR
    # -------------------------------------------------------------------
    with st.sidebar:
        st.markdown('<div class="sidebar-brand">CropCast</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-tagline">AI-Powered Yield Intelligence</div>', unsafe_allow_html=True)

        # Crop selection
        st.markdown('<div class="input-section-title">Crop Selection</div>', unsafe_allow_html=True)
        crop_options = sorted(encoders["Crop"].keys())
        state_options = sorted(encoders["State"].keys())
        season_options = sorted(encoders["Season"].keys())

        selected_crop = st.selectbox("Crop", crop_options, index=crop_options.index("Rice"))
        selected_state = st.selectbox("State", state_options)
        selected_season = st.selectbox("Season", season_options)

        # Agronomic inputs
        st.markdown('<div class="input-section-title">Agronomic Parameters</div>', unsafe_allow_html=True)

        annual_rainfall = st.slider(
            "Annual Rainfall (mm)", 300.0, 3500.0, 1200.0, 50.0,
        )
        area = st.number_input(
            "Area (hectares)", 1.0, 10_000_000.0, 10_000.0, 1000.0,
        )
        fertilizer = st.number_input(
            "Fertilizer (tonnes)", 0.1, 20_000_000.0, 100_000.0, 10_000.0,
        )
        pesticide = st.number_input(
            "Pesticide (tonnes)", 0.1, 500_000.0, 5_000.0, 500.0,
        )
        production = st.number_input(
            "Production (tonnes)", 1.0, 100_000_000.0, 50_000.0, 5_000.0,
        )

        st.markdown("", unsafe_allow_html=True)
        predict_button = st.button("Predict Yield", use_container_width=True)

    # -------------------------------------------------------------------
    # HERO BANNER
    # -------------------------------------------------------------------
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">Crop Yield Prediction</div>
            <div class="hero-subtitle">
                Powered by XGBoost trained on 24 years of Indian agricultural data.
                Select parameters in the sidebar and predict yield for any combination of
                crop, state, and growing season.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -------------------------------------------------------------------
    # PREDICTION RESULT + HISTORICAL TREND (side by side)
    # -------------------------------------------------------------------
    col_pred, col_trend = st.columns([2, 3], gap="large")

    with col_pred:
        st.markdown('<div class="section-header"><span class="icon">&#x1F3AF;</span> Prediction</div>', unsafe_allow_html=True)

        if predict_button:
            # Encode inputs
            crop_enc = encoders["Crop"][selected_crop]
            state_enc = encoders["State"][selected_state]
            season_enc = encoders["Season"][selected_season]

            features = np.array([[
                2020, crop_enc, season_enc, state_enc,
                annual_rainfall,
                np.log1p(area), np.log1p(production),
                np.log1p(fertilizer), np.log1p(pesticide),
            ]])
            features_scaled = scaler.transform(features)
            prediction = max(0, model.predict(features_scaled)[0])

            # Metric card
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Predicted Yield</div>
                    <div class="metric-value">{prediction:.2f}</div>
                    <div class="metric-unit">tonnes / hectare</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Historical context
            crop_data = df[df["Crop"] == selected_crop]
            if len(crop_data) > 0:
                median_yield = crop_data["Yield"].median()
                pct = prediction / median_yield * 100 if median_yield > 0 else 0
                pct_color = "#10b981" if pct >= 90 else "#f59e0b" if pct >= 70 else "#ef4444"
                st.markdown(
                    f"""
                    <div class="context-badge">
                        Historical median: <strong>{median_yield:.2f}</strong> &nbsp;|&nbsp;
                        Prediction is <strong style="color: {pct_color}">{pct:.0f}%</strong> of median
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Quick stats
            st.markdown(
                f"""
                <div class="stats-row">
                    <div class="stat-item">
                        <div class="stat-number">{selected_crop}</div>
                        <div class="stat-label">Crop</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-number">{annual_rainfall:.0f}</div>
                        <div class="stat-label">Rainfall (mm)</div>
                    </div>
                    <div class="stat-item">
                        <div class="stat-number">{area:,.0f}</div>
                        <div class="stat-label">Area (ha)</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="info-placeholder">
                    <span class="icon">&#x1F33E;</span>
                    Configure parameters in the sidebar<br/>and click <strong>Predict Yield</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_trend:
        st.markdown('<div class="section-header"><span class="icon">&#x1F4C8;</span> Historical Yield Trend</div>', unsafe_allow_html=True)

        mask = (df["Crop"] == selected_crop) & (df["State"] == selected_state)
        trend_data = df[mask].groupby("Crop_Year")["Yield"].median().reset_index()

        if len(trend_data) > 0:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=trend_data["Crop_Year"],
                y=trend_data["Yield"],
                mode="lines+markers",
                line=dict(color="#10b981", width=3, shape="spline"),
                marker=dict(size=7, color="#10b981", line=dict(width=2, color="#0a0e1a")),
                fill="tozeroy",
                fillcolor="rgba(16, 185, 129, 0.08)",
                name="Median Yield",
                hovertemplate="<b>%{x}</b><br>Yield: %{y:.2f}<extra></extra>",
            ))
            fig.update_layout(
                **PLOTLY_LAYOUT,
                title=f"{selected_crop} in {selected_state}",
                xaxis_title="Year",
                yaxis_title="Yield",
                showlegend=False,
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown(
                f"""
                <div class="info-placeholder">
                    <span class="icon">&#x1F4CA;</span>
                    No historical data for<br/><strong>{selected_crop}</strong> in <strong>{selected_state}</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # -------------------------------------------------------------------
    # DIVIDER
    # -------------------------------------------------------------------
    st.markdown('<div class="styled-divider"></div>', unsafe_allow_html=True)

    # -------------------------------------------------------------------
    # FEATURE IMPORTANCE + MODEL INFO (tabbed)
    # -------------------------------------------------------------------
    tab_importance, tab_compare, tab_about = st.tabs(["Feature Importance", "Crop Comparison", "About Model"])

    with tab_importance:
        st.markdown('<div class="section-header"><span class="icon">&#x1F50D;</span> What Drives Predictions?</div>', unsafe_allow_html=True)

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_)
        else:
            importances = None

        if importances is not None:
            imp_df = pd.DataFrame({
                "Feature": FEATURE_NAMES,
                "Importance": importances,
            }).sort_values("Importance", ascending=True)

            # Color scale: viridis-like from muted to bright
            colors = [
                f"rgba({int(16 + (139-16)*v)}, {int(185 - (185-92)*v*0.3)}, {int(129 + (246-129)*v)}, 0.85)"
                for v in np.linspace(0, 1, len(imp_df))
            ]

            fig_imp = go.Figure(go.Bar(
                x=imp_df["Importance"],
                y=imp_df["Feature"],
                orientation="h",
                marker=dict(
                    color=colors,
                    line=dict(width=0),
                    cornerradius=6,
                ),
                hovertemplate="<b>%{y}</b><br>Importance: %{x:.4f}<extra></extra>",
            ))
            fig_imp.update_layout(
                **PLOTLY_LAYOUT,
                title="Feature Importance (XGBoost)",
                xaxis_title="Importance Score",
                yaxis_title="",
                height=420,
                showlegend=False,
            )
            st.plotly_chart(fig_imp, use_container_width=True)

            st.markdown(
                """
                <div class="glass-card" style="padding: 1.25rem 1.5rem;">
                    <span style="color: #10b981; font-weight: 600;">Key Insight:</span>
                    <span style="color: #94a3b8;">
                    Crop type is the strongest predictor (39%), followed by Production (21%) and Season (13%).
                    This aligns with agronomy: different crops have fundamentally different yield potentials,
                    and production scale captures the intensity of farming operations.
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_compare:
        st.markdown('<div class="section-header"><span class="icon">&#x1F30D;</span> Yield Distribution by Crop</div>', unsafe_allow_html=True)

        crop_medians = df.groupby("Crop")["Yield"].median().sort_values(ascending=True).reset_index()

        # Distinct color per crop
        crop_colors = {
            "Sesamum": "#ef4444", "Urad": "#f59e0b", "Groundnut": "#eab308",
            "Moong(Green Gram)": "#22c55e", "Maize": "#10b981", "Rice": "#3b82f6",
            "Potato": "#8b5cf6", "Sugarcane": "#ec4899",
        }
        bar_colors = [crop_colors.get(c, "#64748b") for c in crop_medians["Crop"]]

        fig_box = go.Figure(go.Bar(
            x=crop_medians["Yield"],
            y=crop_medians["Crop"],
            orientation="h",
            marker=dict(color=bar_colors, cornerradius=6),
            hovertemplate="<b>%{y}</b><br>Median Yield: %{x:.2f}<extra></extra>",
        ))
        fig_box.update_layout(
            **PLOTLY_LAYOUT,
            title="Median Yield by Crop",
            xaxis_title="Median Yield",
            yaxis_title="",
            height=400,
            showlegend=False,
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with tab_about:
        st.markdown('<div class="section-header"><span class="icon">&#x2699;</span> Model Details</div>', unsafe_allow_html=True)

        about_cols = st.columns(3)
        model_stats = [
            ("XGBoost", "Algorithm", "#10b981"),
            ("0.978", "R-Squared", "#3b82f6"),
            ("2.64", "RMSE", "#8b5cf6"),
        ]
        for col, (val, label, color) in zip(about_cols, model_stats):
            col.markdown(
                f"""
                <div class="stat-item" style="padding: 1.5rem;">
                    <div class="stat-number" style="color: {color}; font-size: 1.8rem;">{val}</div>
                    <div class="stat-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class="glass-card" style="margin-top: 1.5rem;">
                <p style="color: #94a3b8; line-height: 1.7; margin: 0;">
                    <strong style="color: #f1f5f9;">Training Data:</strong> 5,600 rows (1997-2017) covering 8 major crops across 30 Indian states.<br/>
                    <strong style="color: #f1f5f9;">Test Data:</strong> 676 rows (2018-2020) for chronological out-of-sample evaluation.<br/>
                    <strong style="color: #f1f5f9;">Tuning:</strong> RandomizedSearchCV with 5-fold TimeSeriesSplit cross-validation.<br/>
                    <strong style="color: #f1f5f9;">Best Params:</strong> max_depth=3, learning_rate=0.2, n_estimators=300, subsample=0.7
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -------------------------------------------------------------------
    # FOOTER
    # -------------------------------------------------------------------
    st.markdown(
        """
        <div class="premium-footer">
            CROPCAST &nbsp;&middot;&nbsp; Built with Streamlit &nbsp;&middot;&nbsp;
            Data: Kaggle Crop Yield Dataset (1997-2020) &nbsp;&middot;&nbsp;
            XGBoost R&sup2; = 0.978
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
