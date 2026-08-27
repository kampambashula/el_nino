import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from utils import (
    load_data, fit_sarimax, sarimax_grid_search, sarimax_phase_probabilities,
    PHASE_LABELS, PHASE_COLORS
)

st.set_page_config(page_title="Statistical Forecast", page_icon="📈", layout="wide")
st.title("📈 Statistical Forecast — SARIMAX")

st.markdown(
    "This page fits a **Seasonal ARIMA (SARIMAX)** model — the gold-standard "
    "classical technique for time series with trend, autocorrelation, and an "
    "annual seasonal cycle — to the ONI anomaly series, and forecasts forward "
    "with a formal confidence interval."
)

df = load_data(st.session_state.get("uploaded_bytes"))
s = df.set_index("date")["value"].asfreq("MS").interpolate(limit_direction="both")

# ---------------------------------------------------------------------------
# Stationarity diagnostics
# ---------------------------------------------------------------------------
st.subheader("1. Stationarity check (Augmented Dickey-Fuller test)")
from statsmodels.tsa.stattools import adfuller

adf_result = adfuller(s.dropna())
c1, c2, c3 = st.columns(3)
c1.metric("ADF statistic", f"{adf_result[0]:.3f}")
c2.metric("p-value", f"{adf_result[1]:.4f}")
c3.metric("Stationary?", "Yes" if adf_result[1] < 0.05 else "No (differencing needed)")
st.caption(
    "A p-value below 0.05 indicates the series is stationary. SARIMAX's "
    "'I' (integrated) term differences the series automatically when it is not."
)

# ---------------------------------------------------------------------------
# ACF / PACF
# ---------------------------------------------------------------------------
st.subheader("2. Autocorrelation structure")
from statsmodels.tsa.stattools import acf, pacf

nlags = 36
acf_vals = acf(s.dropna(), nlags=nlags)
pacf_vals = pacf(s.dropna(), nlags=nlags)
ci = 1.96 / np.sqrt(len(s.dropna()))

cc1, cc2 = st.columns(2)
with cc1:
    fig_acf = go.Figure()
    fig_acf.add_trace(go.Bar(x=list(range(nlags + 1)), y=acf_vals, marker_color="#3B82F6"))
    fig_acf.add_hline(y=ci, line_dash="dot", line_color="gray")
    fig_acf.add_hline(y=-ci, line_dash="dot", line_color="gray")
    fig_acf.update_layout(title="ACF", height=300, plot_bgcolor="white",
                           margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_acf, use_container_width=True)
with cc2:
    fig_pacf = go.Figure()
    fig_pacf.add_trace(go.Bar(x=list(range(nlags + 1)), y=pacf_vals, marker_color="#8B5CF6"))
    fig_pacf.add_hline(y=ci, line_dash="dot", line_color="gray")
    fig_pacf.add_hline(y=-ci, line_dash="dot", line_color="gray")
    fig_pacf.update_layout(title="PACF", height=300, plot_bgcolor="white",
                            margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_pacf, use_container_width=True)

st.caption(
    "The strong ~12-month periodicity visible in the ACF confirms an annual "
    "seasonal component, justifying the seasonal (12-month) term in SARIMAX."
)

# ---------------------------------------------------------------------------
# Model fitting
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("3. Fit SARIMAX model")

auto_select = st.checkbox("Auto-select model order via AIC grid search (recommended)", value=True)

if auto_select:
    with st.spinner("Running AIC grid search over candidate SARIMAX orders..."):
        order, seasonal_order, best_aic = sarimax_grid_search(s)
    st.success(f"Best model: SARIMAX{order} x {seasonal_order} — AIC = {best_aic:.1f}")
else:
    col_a, col_b = st.columns(2)
    with col_a:
        p = st.number_input("p (AR order)", 0, 3, 1)
        d = st.number_input("d (differencing)", 0, 2, 1)
        q = st.number_input("q (MA order)", 0, 3, 1)
    with col_b:
        P = st.number_input("Seasonal P", 0, 2, 1)
        D = st.number_input("Seasonal D", 0, 2, 1)
        Q = st.number_input("Seasonal Q", 0, 2, 1)
    order = (p, d, q)
    seasonal_order = (P, D, Q, 12)

with st.spinner("Fitting SARIMAX..."):
    res = fit_sarimax(tuple(s.values), tuple(s.index), order=order, seasonal_order=seasonal_order)

st.session_state["sarimax_order"] = order
st.session_state["sarimax_seasonal_order"] = seasonal_order

m1, m2, m3 = st.columns(3)
m1.metric("AIC", f"{res.aic:.1f}")
m2.metric("BIC", f"{res.bic:.1f}")
m3.metric("Log-likelihood", f"{res.llf:.1f}")

# ---------------------------------------------------------------------------
# Residual diagnostics
# ---------------------------------------------------------------------------
with st.expander("Residual diagnostics"):
    resid = res.resid.dropna()
    fig_resid = go.Figure()
    fig_resid.add_trace(go.Scatter(x=resid.index, y=resid, mode="lines",
                                    line=dict(color="#DC2626", width=1)))
    fig_resid.update_layout(title="Residuals over time", height=280, plot_bgcolor="white",
                             margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_resid, use_container_width=True)
    from statsmodels.stats.diagnostic import acorr_ljungbox
    lb = acorr_ljungbox(resid, lags=[12], return_df=True)
    st.write("Ljung-Box test (lag 12) — p-value:", f"{lb['lb_pvalue'].iloc[0]:.4f}")
    st.caption("A p-value > 0.05 suggests residuals are white noise (good fit).")

# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("4. Forecast forward")

horizon = st.slider("Forecast horizon (months ahead)", 1, 12, 3)
fc = res.get_forecast(steps=horizon)
mean_fc = fc.predicted_mean
ci_fc = fc.conf_int(alpha=0.05)

hist_tail = s.tail(48)
fig_fc = go.Figure()
fig_fc.add_trace(go.Scatter(x=hist_tail.index, y=hist_tail.values, mode="lines",
                             name="Observed", line=dict(color="#111827")))
fig_fc.add_trace(go.Scatter(x=mean_fc.index, y=mean_fc.values, mode="lines+markers",
                             name="Forecast", line=dict(color="#2563EB", dash="dash")))
fig_fc.add_trace(go.Scatter(
    x=list(mean_fc.index) + list(mean_fc.index[::-1]),
    y=list(ci_fc.iloc[:, 1]) + list(ci_fc.iloc[:, 0][::-1]),
    fill="toself", fillcolor="rgba(37,99,235,0.15)", line=dict(color="rgba(0,0,0,0)"),
    name="95% CI"
))
fig_fc.add_hline(y=0.5, line_dash="dot", line_color=PHASE_COLORS["elnino"])
fig_fc.add_hline(y=-0.5, line_dash="dot", line_color=PHASE_COLORS["lanina"])
fig_fc.update_layout(height=440, plot_bgcolor="white", xaxis_title="Date",
                      yaxis_title="Anomaly (°C)", margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig_fc, use_container_width=True)

probs, mean_val, se_val, _ = sarimax_phase_probabilities(res, horizon)
target_month = mean_fc.index[-1].strftime("%B %Y")

st.subheader(f"Statistical phase probability for {target_month}")
st.caption(
    f"Forecast mean = {mean_val:.2f}°C ± {se_val:.2f} (std. error). "
    "Probabilities computed via the normal CDF of the forecast distribution "
    "against the ±0.5°C ENSO thresholds."
)
pc1, pc2, pc3 = st.columns(3)
pc1.metric("La Niña probability", f"{probs['lanina']*100:.1f}%")
pc2.metric("Neutral probability", f"{probs['neutral']*100:.1f}%")
pc3.metric("El Niño probability", f"{probs['elnino']*100:.1f}%")

st.session_state["sarimax_probs"] = probs
st.session_state["sarimax_horizon"] = horizon