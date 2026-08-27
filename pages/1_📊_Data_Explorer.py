import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from utils import load_data, PHASE_LABELS, PHASE_COLORS

st.set_page_config(page_title="Data Explorer", page_icon="📊", layout="wide")
st.title("📊 Data Explorer")

df = load_data(st.session_state.get("uploaded_bytes"))

# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
years = sorted(df["year"].unique())
yr_range = st.slider("Year range", int(years[0]), int(years[-1]),
                      (int(years[0]), int(years[-1])))
dff = df[(df["year"] >= yr_range[0]) & (df["year"] <= yr_range[1])]

st.markdown("---")

# ---------------------------------------------------------------------------
# Time series + phase shading
# ---------------------------------------------------------------------------
st.subheader("Anomaly time series with ENSO phase shading")

fig = go.Figure()
for phase in ["lanina", "neutral", "elnino"]:
    mask = dff["phase_trimester"] == phase
    fig.add_trace(go.Bar(
        x=dff.loc[mask, "date"], y=dff.loc[mask, "value"],
        marker_color=PHASE_COLORS[phase], name=PHASE_LABELS[phase], width=20 * 86400000
    ))
fig.update_layout(barmode="overlay", height=420, plot_bgcolor="white",
                   xaxis_title="Date", yaxis_title="ONI anomaly (°C)",
                   margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Phase distribution & seasonality
# ---------------------------------------------------------------------------
c1, c2 = st.columns(2)

with c1:
    st.subheader("Phase distribution")
    counts = dff["phase_trimester"].value_counts().reindex(
        ["lanina", "neutral", "elnino"]).fillna(0)
    fig2 = go.Figure(go.Pie(
        labels=[PHASE_LABELS[p] for p in counts.index], values=counts.values,
        marker_colors=[PHASE_COLORS[p] for p in counts.index], hole=0.45
    ))
    fig2.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig2, use_container_width=True)

with c2:
    st.subheader("Average anomaly by calendar month")
    monthly = dff.groupby("month")["value"].mean()
    fig3 = px.bar(x=monthly.index, y=monthly.values,
                  labels={"x": "Month", "y": "Mean anomaly (°C)"})
    fig3.update_traces(marker_color="#6366F1")
    fig3.update_layout(height=350, plot_bgcolor="white",
                        margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig3, use_container_width=True)

# ---------------------------------------------------------------------------
# Seasonal decomposition
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Seasonal decomposition (trend / seasonal / residual)")
st.caption("Classical additive decomposition of the full monthly anomaly series.")

from statsmodels.tsa.seasonal import seasonal_decompose

s = df.set_index("date")["value"].asfreq("MS").interpolate(limit_direction="both")
decomp = seasonal_decompose(s, model="additive", period=12)

fig4 = go.Figure()
fig4.add_trace(go.Scatter(x=s.index, y=decomp.trend, name="Trend", line=dict(color="#111827")))
fig4.add_trace(go.Scatter(x=s.index, y=decomp.seasonal, name="Seasonal", line=dict(color="#059669")))
fig4.add_trace(go.Scatter(x=s.index, y=decomp.resid, name="Residual", line=dict(color="#DC2626", width=1)))
fig4.update_layout(height=420, plot_bgcolor="white",
                    margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig4, use_container_width=True)

# ---------------------------------------------------------------------------
# Raw data
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Raw data")
st.dataframe(dff.drop(columns=["month", "year"]), use_container_width=True, height=300)