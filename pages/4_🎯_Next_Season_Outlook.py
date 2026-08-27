import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from utils import (
    load_data, build_feature_frame, fit_sarimax, sarimax_grid_search,
    sarimax_phase_probabilities, train_ml_classifier, ml_predict_next,
    markov_transition_matrix, markov_forecast, blend_probabilities,
    classify_phase, LAGS, PHASE_LABELS, PHASE_COLORS, PHASES
)

st.set_page_config(page_title="Next Season Outlook", page_icon="🎯", layout="wide")
st.title("🎯 Next Season Outlook")
st.markdown(
    "The final probability forecast, **blending three independent methods**: "
    "the statistical SARIMAX model, the gradient-boosted ML classifier, and "
    "a classical Markov-chain transition model. Combining diverse models "
    "reduces the risk of any single model's blind spots dominating the call."
)

df = load_data(st.session_state.get("uploaded_bytes"))
s = df.set_index("date")["value"].asfreq("MS").interpolate(limit_direction="both")

horizon = st.slider("Forecast horizon (months ahead)", 1, 6, 3, key="outlook_horizon")
target_month = s.index[-1] + pd.DateOffset(months=horizon)
st.caption(f"Forecasting **{target_month.strftime('%B %Y')}**, "
           f"based on data through {s.index[-1].strftime('%B %Y')}.")

weight_sarimax = st.sidebar.slider("Weight: SARIMAX", 0.0, 1.0, 0.4, 0.05)
weight_ml = st.sidebar.slider("Weight: ML classifier", 0.0, 1.0, 0.4, 0.05)
weight_markov = st.sidebar.slider("Weight: Markov chain", 0.0, 1.0, 0.2, 0.05)
st.sidebar.caption("Adjust how much each method contributes to the blended forecast.")

with st.spinner("Running SARIMAX..."):
    order, seasonal_order, _ = sarimax_grid_search(s)
    res = fit_sarimax(tuple(s.values), tuple(s.index), order=order, seasonal_order=seasonal_order)
    sarimax_probs, mean_val, se_val, _ = sarimax_phase_probabilities(res, horizon)

with st.spinner("Training ML classifier..."):
    feat = build_feature_frame(df, horizon)
    records = tuple(map(tuple, feat.values))
    columns = tuple(feat.columns)
    bundle = train_ml_classifier(records, columns, horizon)

    latest_feat = {"anom": s.iloc[-1]}
    for lag in LAGS:
        latest_feat[f"lag_{lag}"] = s.iloc[-1 - lag] if len(s) > lag else np.nan
    latest_feat["roll_mean_3"] = s.iloc[-3:].mean()
    latest_feat["roll_std_3"] = s.iloc[-3:].std()
    latest_feat["roll_mean_6"] = s.iloc[-6:].mean()
    latest_feat["diff_1"] = s.iloc[-1] - s.iloc[-2]
    latest_feat["diff_3"] = s.iloc[-1] - s.iloc[-4]
    latest_feat["month_sin"] = np.sin(2 * np.pi * target_month.month / 12)
    latest_feat["month_cos"] = np.cos(2 * np.pi * target_month.month / 12)
    ml_probs = ml_predict_next(bundle, pd.Series(latest_feat))

with st.spinner("Computing Markov-chain transition forecast..."):
    trans = markov_transition_matrix(df)
    current_phase = classify_phase(s.iloc[-1])
    markov_probs = markov_forecast(trans, current_phase, horizon)

blended = blend_probabilities(
    sarimax_probs, ml_probs, markov_probs,
    weights=[weight_sarimax, weight_ml, weight_markov]
)

# ---------------------------------------------------------------------------
# Headline call
# ---------------------------------------------------------------------------
st.markdown("---")
winner = max(blended, key=blended.get)
st.subheader(f"Blended forecast for {target_month.strftime('%B %Y')}")

hc1, hc2, hc3 = st.columns(3)
hc1.metric("La Niña", f"{blended['lanina']*100:.1f}%")
hc2.metric("Neutral", f"{blended['neutral']*100:.1f}%")
hc3.metric("El Niño", f"{blended['elnino']*100:.1f}%")

st.info(
    f"**Most likely phase: {PHASE_LABELS[winner]}** "
    f"({blended[winner]*100:.1f}% probability)"
)

fig_final = go.Figure(go.Bar(
    x=[PHASE_LABELS[p] for p in PHASES],
    y=[blended[p] for p in PHASES],
    marker_color=[PHASE_COLORS[p] for p in PHASES],
    text=[f"{blended[p]*100:.1f}%" for p in PHASES],
    textposition="outside",
))
fig_final.update_layout(height=380, plot_bgcolor="white", yaxis_range=[0, 1],
                         yaxis_title="Probability", margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig_final, use_container_width=True)

# ---------------------------------------------------------------------------
# Method breakdown
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Breakdown by method")

comp_df = pd.DataFrame({
    "SARIMAX": [sarimax_probs[p] for p in PHASES],
    "ML classifier": [ml_probs.get(p, 0) for p in PHASES],
    "Markov chain": [markov_probs.get(p, 0) for p in PHASES],
    "Blended": [blended[p] for p in PHASES],
}, index=[PHASE_LABELS[p] for p in PHASES])

fig_comp = go.Figure()
for col in comp_df.columns:
    fig_comp.add_trace(go.Bar(name=col, x=comp_df.index, y=comp_df[col]))
fig_comp.update_layout(barmode="group", height=400, plot_bgcolor="white",
                        yaxis_title="Probability", yaxis_range=[0, 1],
                        margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig_comp, use_container_width=True)
st.dataframe((comp_df * 100).round(1).astype(str) + "%", use_container_width=True)

with st.expander("Method details"):
    st.markdown(f"""
- **SARIMAX** — order {order} × seasonal {seasonal_order}, forecast mean
  {mean_val:.2f}°C ± {se_val:.2f}°C standard error.
- **ML classifier** — Gradient Boosting, {bundle['mean_cv_accuracy']*100:.1f}%
  cross-validated accuracy at this horizon.
- **Markov chain** — current phase is **{PHASE_LABELS[current_phase]}**;
  transition probabilities estimated from {len(df)} months of history.
""")
    st.write("Transition matrix (row = current phase, column = next phase):")
    st.dataframe(trans.rename(index=PHASE_LABELS, columns=PHASE_LABELS).round(3),
                 use_container_width=True)

st.caption(
    "⚠️ ENSO forecasting is inherently uncertain, especially beyond 6 months "
    "and across the boreal-spring 'predictability barrier'. Treat these "
    "probabilities as a data-driven guide, not a certainty — compare against "
    "official outlooks (e.g. NOAA CPC / IRI) for operational decisions."
)