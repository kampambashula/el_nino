import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from utils import load_data, PHASE_LABELS, PHASE_COLORS, classify_phase

st.set_page_config(
    page_title="ENSO Forecast",
    page_icon="🌊",
    layout="wide",
)

st.title("🌊 ENSO Forecast — El Niño / La Niña Prediction")
st.caption(
    "Statistical & machine-learning forecasting of the El Niño–Southern "
    "Oscillation (ENSO), built on NOAA-style Oceanic Niño Index (ONI) data."
)

# ---------------------------------------------------------------------------
# Sidebar: data source
# ---------------------------------------------------------------------------
st.sidebar.header("Data source")
uploaded = st.sidebar.file_uploader(
    "Upload your own ENSO CSV (optional)", type=["csv"],
    help="Must contain: date, ANOM, ANOM_trimester_round, phase_trimester columns "
         "(same schema as the bundled dataset). Leave empty to use the bundled data."
)
uploaded_bytes = uploaded.read() if uploaded is not None else None
if uploaded_bytes is not None:
    st.session_state["uploaded_bytes"] = uploaded_bytes
elif "uploaded_bytes" not in st.session_state:
    st.session_state["uploaded_bytes"] = None

df = load_data(st.session_state["uploaded_bytes"])

st.sidebar.success(f"Loaded {len(df):,} monthly records "
                    f"({df['date'].min().year}–{df['date'].max().year})")
st.sidebar.markdown("---")
st.sidebar.markdown(
    "### Pages\n"
    "- **📊 Data Explorer** — historical patterns\n"
    "- **📈 Statistical Forecast** — SARIMAX time-series model\n"
    "- **🤖 ML Prediction** — gradient-boosted classifier\n"
    "- **🎯 Next Season Outlook** — combined probability forecast"
)

# ---------------------------------------------------------------------------
# Headline metrics
# ---------------------------------------------------------------------------
latest = df.dropna(subset=["value"]).iloc[-1]
current_phase = classify_phase(latest["value"])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Latest month", latest["date"].strftime("%b %Y"))
col2.metric("Latest anomaly (°C)", f"{latest['value']:.2f}")
col3.metric("Current phase", PHASE_LABELS[current_phase])
col4.metric("Record span", f"{df['date'].min().year}–{df['date'].max().year}")

st.markdown("---")

# ---------------------------------------------------------------------------
# Overview chart
# ---------------------------------------------------------------------------
st.subheader("Sea-surface temperature anomaly, full history")

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=df["date"], y=df["value"], mode="lines",
    line=dict(color="#374151", width=1),
    name="ONI anomaly (°C)"
))
fig.add_hrect(y0=0.5, y1=df["value"].max() + 0.5, fillcolor=PHASE_COLORS["elnino"],
              opacity=0.08, line_width=0)
fig.add_hrect(y0=df["value"].min() - 0.5, y1=-0.5, fillcolor=PHASE_COLORS["lanina"],
              opacity=0.08, line_width=0)
fig.add_hline(y=0.5, line_dash="dot", line_color=PHASE_COLORS["elnino"],
              annotation_text="El Niño threshold (+0.5°C)")
fig.add_hline(y=-0.5, line_dash="dot", line_color=PHASE_COLORS["lanina"],
              annotation_text="La Niña threshold (-0.5°C)")
fig.update_layout(
    height=420, margin=dict(l=10, r=10, t=10, b=10),
    xaxis_title="Date", yaxis_title="Anomaly (°C)",
    plot_bgcolor="white",
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("""
### About this app
This app models the **Oceanic Niño Index (ONI)** — the 3-month running-mean
sea-surface-temperature anomaly used by NOAA to define ENSO phases:

- **El Niño**: ONI ≥ +0.5 °C
- **La Niña**: ONI ≤ −0.5 °C
- **Neutral**: in between

It combines three complementary forecasting approaches, all detailed on the
following pages:

1. **SARIMAX** (Seasonal AutoRegressive Integrated Moving Average with
   eXogenous factors) — a classical statistical time-series model that
   captures trend, autocorrelation, and the annual seasonal cycle, producing
   a forecast with a formal confidence interval.
2. **Gradient-boosted classifier** — a machine-learning model trained on
   lagged anomalies and seasonal features, validated with time-series
   cross-validation, that directly estimates phase probabilities.
3. **Markov chain** — a classical stochastic baseline using historical
   phase-to-phase transition probabilities.

The **Next Season Outlook** page blends all three into a single probability
forecast for El Niño, La Niña, or Neutral conditions.
""")