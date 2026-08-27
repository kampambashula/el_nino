import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from utils import (
    load_data, build_feature_frame, train_ml_classifier, ml_predict_next,
    PHASE_LABELS, PHASE_COLORS, PHASES
)

st.set_page_config(page_title="ML Prediction", page_icon="🤖", layout="wide")
st.title("🤖 Machine-Learning Prediction")

st.markdown(
    "This page trains a **Gradient Boosting classifier** on lagged anomaly "
    "features (multiple lags, rolling statistics, seasonal encoding) to "
    "directly estimate the probability of each ENSO phase at a chosen "
    "horizon. It is validated with **time-series cross-validation** "
    "(train on the past, test on the future — never the reverse) to avoid "
    "look-ahead bias."
)

df = load_data(st.session_state.get("uploaded_bytes"))

horizon = st.slider("Prediction horizon (months ahead)", 1, 12, 3, key="ml_horizon")

feat = build_feature_frame(df, horizon)
records = tuple(map(tuple, feat.values))
columns = tuple(feat.columns)

with st.spinner("Training gradient-boosted classifier with time-series CV..."):
    bundle = train_ml_classifier(records, columns, horizon)

st.subheader("1. Cross-validated performance")
c1, c2 = st.columns([1, 2])
with c1:
    st.metric("Mean CV accuracy (5 folds)", f"{bundle['mean_cv_accuracy']*100:.1f}%")
    st.caption("Baseline (always predict majority class / neutral) is typically ~45-55%.")
with c2:
    fig_cv = px.bar(x=[f"Fold {i+1}" for i in range(len(bundle["cv_accuracies"]))],
                     y=bundle["cv_accuracies"], labels={"x": "", "y": "Accuracy"})
    fig_cv.update_traces(marker_color="#059669")
    fig_cv.update_layout(height=280, plot_bgcolor="white", yaxis_range=[0, 1],
                          margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_cv, use_container_width=True)

with st.expander("Per-class precision / recall (last CV fold)"):
    rep = bundle["cv_reports"][-1]
    rep_df = pd.DataFrame(rep).T
    rep_df.index = [PHASE_LABELS.get(i, i) for i in rep_df.index]
    st.dataframe(rep_df.round(3), use_container_width=True)

# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------
st.subheader("2. Which features drive the prediction?")
fi = pd.Series(bundle["feature_importances"]).sort_values(ascending=True)
fig_fi = go.Figure(go.Bar(x=fi.values, y=fi.index, orientation="h", marker_color="#6366F1"))
fig_fi.update_layout(height=380, plot_bgcolor="white", margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig_fi, use_container_width=True)

# ---------------------------------------------------------------------------
# Live prediction
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("3. Live prediction for the upcoming season")

latest_row = feat.iloc[[-1]].copy()  # most recent row used only for its features
# Rebuild the very latest feature vector directly from data (not requiring a
# known target), so we can predict beyond the labeled history.
from utils import LAGS

s_full = df.set_index("date")["value"].asfreq("MS").interpolate(limit_direction="both")
latest_feat = {}
latest_feat["anom"] = s_full.iloc[-1]
for lag in LAGS:
    latest_feat[f"lag_{lag}"] = s_full.iloc[-1 - lag] if len(s_full) > lag else np.nan
latest_feat["roll_mean_3"] = s_full.iloc[-3:].mean()
latest_feat["roll_std_3"] = s_full.iloc[-3:].std()
latest_feat["roll_mean_6"] = s_full.iloc[-6:].mean()
latest_feat["diff_1"] = s_full.iloc[-1] - s_full.iloc[-2]
latest_feat["diff_3"] = s_full.iloc[-1] - s_full.iloc[-4]
target_month = (s_full.index[-1] + pd.DateOffset(months=horizon))
latest_feat["month_sin"] = np.sin(2 * np.pi * target_month.month / 12)
latest_feat["month_cos"] = np.cos(2 * np.pi * target_month.month / 12)

latest_series = pd.Series(latest_feat)
ml_probs = ml_predict_next(bundle, latest_series)

st.caption(f"Prediction target: **{target_month.strftime('%B %Y')}** "
           f"(based on data through {s_full.index[-1].strftime('%B %Y')})")

mc1, mc2, mc3 = st.columns(3)
mc1.metric("La Niña probability", f"{ml_probs.get('lanina', 0)*100:.1f}%")
mc2.metric("Neutral probability", f"{ml_probs.get('neutral', 0)*100:.1f}%")
mc3.metric("El Niño probability", f"{ml_probs.get('elnino', 0)*100:.1f}%")

fig_probs = go.Figure(go.Bar(
    x=[PHASE_LABELS[p] for p in PHASES],
    y=[ml_probs.get(p, 0) for p in PHASES],
    marker_color=[PHASE_COLORS[p] for p in PHASES],
))
fig_probs.update_layout(height=320, plot_bgcolor="white", yaxis_range=[0, 1],
                         yaxis_title="Probability", margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig_probs, use_container_width=True)

st.session_state["ml_probs"] = ml_probs
st.session_state["ml_target_month"] = target_month