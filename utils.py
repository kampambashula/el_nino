"""
Shared utilities for the ENSO Forecast app.
Handles data loading, feature engineering, statistical (SARIMAX) forecasting,
and machine-learning phase-probability estimation.
"""
import os
import warnings
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats as sp_stats

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_PATH = os.path.join(ROOT_DIR, "data", "enso_data.csv")

PHASES = ["lanina", "neutral", "elnino"]
PHASE_LABELS = {"lanina": "La Niña", "neutral": "Neutral", "elnino": "El Niño"}
PHASE_COLORS = {"lanina": "#3B82F6", "neutral": "#9CA3AF", "elnino": "#EF4444"}

# Standard NOAA ONI thresholds (°C anomaly)
EL_NINO_THRESH = 0.5
LA_NINA_THRESH = -0.5


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(uploaded_bytes: bytes | None = None) -> pd.DataFrame:
    """Load the ENSO CSV either from an uploaded file or the bundled default."""
    if uploaded_bytes is not None:
        import io
        df = pd.read_csv(io.BytesIO(uploaded_bytes))
    else:
        df = pd.read_csv(DEFAULT_DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Use the trimester (3-month running mean) anomaly as the primary series -
    # this mirrors how NOAA's Oceanic Niño Index (ONI) is actually defined,
    # and is far smoother / more predictable than the raw monthly anomaly.
    df["value"] = df["ANOM_trimester_round"]
    df["value"] = df["value"].fillna(df["ANOM"])  # fall back for latest rows

    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    return df


def classify_phase(value: float) -> str:
    if value >= EL_NINO_THRESH:
        return "elnino"
    if value <= LA_NINA_THRESH:
        return "lanina"
    return "neutral"


# --------------------------------------------------------------------------
# Feature engineering (for the ML classifier)
# --------------------------------------------------------------------------
LAGS = [1, 2, 3, 6, 9, 12]


def build_feature_frame(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """
    Build a supervised-learning table: lagged anomaly features + seasonal
    encoding -> the ENSO phase `horizon` months ahead.
    """
    s = df.set_index("date")["value"].asfreq("MS")
    s = s.interpolate(limit_direction="both")

    feat = pd.DataFrame(index=s.index)
    feat["anom"] = s
    for lag in LAGS:
        feat[f"lag_{lag}"] = s.shift(lag)
    feat["roll_mean_3"] = s.shift(1).rolling(3).mean()
    feat["roll_std_3"] = s.shift(1).rolling(3).std()
    feat["roll_mean_6"] = s.shift(1).rolling(6).mean()
    feat["diff_1"] = s.diff(1)
    feat["diff_3"] = s.diff(3)
    feat["month_sin"] = np.sin(2 * np.pi * s.index.month / 12)
    feat["month_cos"] = np.cos(2 * np.pi * s.index.month / 12)

    target_val = s.shift(-horizon)
    feat["target_phase"] = target_val.apply(
        lambda v: classify_phase(v) if pd.notna(v) else np.nan
    )
    feat["target_value"] = target_val

    feat = feat.dropna()
    return feat


# --------------------------------------------------------------------------
# Statistical model: SARIMAX
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def fit_sarimax(series_values: tuple, series_index: tuple, order=(1, 1, 1),
                 seasonal_order=(1, 1, 1, 12)):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    idx = pd.DatetimeIndex(series_index)
    y = pd.Series(series_values, index=idx).asfreq("MS")
    y = y.interpolate(limit_direction="both")

    model = SARIMAX(
        y, order=order, seasonal_order=seasonal_order,
        enforce_stationarity=False, enforce_invertibility=False,
    )
    res = model.fit(disp=False)
    return res


def sarimax_grid_search(y: pd.Series, max_p=2, max_q=2):
    """Small AIC-based grid search over a handful of sensible orders."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    best_aic = np.inf
    best_order = None
    best_seasonal = None
    candidates = [
        ((1, 1, 1), (1, 1, 1, 12)),
        ((2, 1, 1), (1, 1, 0, 12)),
        ((1, 1, 2), (0, 1, 1, 12)),
        ((2, 1, 2), (1, 1, 1, 12)),
        ((1, 0, 1), (1, 1, 1, 12)),
    ]
    for order, seasonal in candidates:
        try:
            m = SARIMAX(y, order=order, seasonal_order=seasonal,
                        enforce_stationarity=False, enforce_invertibility=False)
            r = m.fit(disp=False)
            if r.aic < best_aic:
                best_aic = r.aic
                best_order = order
                best_seasonal = seasonal
        except Exception:
            continue
    return best_order or (1, 1, 1), best_seasonal or (1, 1, 1, 12), best_aic


def sarimax_phase_probabilities(res, horizon: int):
    """
    Forecast `horizon` steps ahead and convert the Gaussian forecast
    (mean + standard error) into calibrated phase probabilities using the
    normal CDF against the El Niño / La Niña thresholds.
    """
    fc = res.get_forecast(steps=horizon)
    mean = fc.predicted_mean.iloc[-1]
    se = fc.se_mean.iloc[-1]
    se = max(se, 1e-6)

    p_below_lanina = sp_stats.norm.cdf(LA_NINA_THRESH, loc=mean, scale=se)
    p_above_elnino = 1 - sp_stats.norm.cdf(EL_NINO_THRESH, loc=mean, scale=se)
    p_neutral = max(0.0, 1 - p_below_lanina - p_above_elnino)

    probs = {"lanina": p_below_lanina, "neutral": p_neutral, "elnino": p_above_elnino}
    # normalize (guards against tiny floating point drift)
    total = sum(probs.values())
    probs = {k: v / total for k, v in probs.items()}
    return probs, mean, se, fc


# --------------------------------------------------------------------------
# Machine learning model: Gradient Boosting classifier on lag features
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def train_ml_classifier(df_records: tuple, columns: tuple, horizon: int):
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.preprocessing import LabelEncoder

    feat = pd.DataFrame(list(df_records), columns=columns)
    feature_cols = [c for c in feat.columns if c not in ("target_phase", "target_value")]

    X = feat[feature_cols].values
    le = LabelEncoder()
    le.fit(PHASES)
    y = le.transform(feat["target_phase"].values)

    tscv = TimeSeriesSplit(n_splits=5)
    accs = []
    reports = []
    for train_idx, test_idx in tscv.split(X):
        clf = GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
        )
        clf.fit(X[train_idx], y[train_idx])
        pred = clf.predict(X[test_idx])
        accs.append(accuracy_score(y[test_idx], pred))
        reports.append(
            classification_report(
                y[test_idx], pred, labels=le.transform(PHASES),
                target_names=PHASES, output_dict=True, zero_division=0
            )
        )

    # Final model trained on all available data for live prediction
    final_clf = GradientBoostingClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
    )
    final_clf.fit(X, y)

    return {
        "model": final_clf,
        "label_encoder": le,
        "feature_cols": feature_cols,
        "cv_accuracies": accs,
        "mean_cv_accuracy": float(np.mean(accs)),
        "cv_reports": reports,
        "feature_importances": dict(zip(feature_cols, final_clf.feature_importances_)),
    }


def ml_predict_next(model_bundle, latest_feature_row: pd.Series):
    clf = model_bundle["model"]
    le = model_bundle["label_encoder"]
    cols = model_bundle["feature_cols"]
    X = latest_feature_row[cols].values.reshape(1, -1)
    proba = clf.predict_proba(X)[0]
    classes = le.inverse_transform(clf.classes_)
    return dict(zip(classes, proba))


# --------------------------------------------------------------------------
# Markov-chain transition model (classical stochastic-process baseline)
# --------------------------------------------------------------------------
def markov_transition_matrix(df: pd.DataFrame) -> pd.DataFrame:
    phases = df["phase_trimester"].dropna()
    trans = pd.DataFrame(0, index=PHASES, columns=PHASES, dtype=float)
    seq = phases.values
    for i in range(len(seq) - 1):
        a, b = seq[i], seq[i + 1]
        if a in PHASES and b in PHASES:
            trans.loc[a, b] += 1
    trans = trans.div(trans.sum(axis=1), axis=0).fillna(1 / 3)
    return trans


def markov_forecast(trans: pd.DataFrame, current_phase: str, horizon: int) -> dict:
    state = pd.Series(0.0, index=PHASES)
    if current_phase not in PHASES:
        current_phase = "neutral"
    state[current_phase] = 1.0
    for _ in range(horizon):
        state = state.dot(trans)
    return state.to_dict()


def blend_probabilities(*prob_dicts, weights=None) -> dict:
    if weights is None:
        weights = [1.0] * len(prob_dicts)
    total_w = sum(weights)
    out = {p: 0.0 for p in PHASES}
    for pd_, w in zip(prob_dicts, weights):
        for p in PHASES:
            out[p] += pd_.get(p, 0.0) * w
    out = {k: v / total_w for k, v in out.items()}
    return out
