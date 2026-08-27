# ENSO Forecast — El Niño / La Niña Prediction App

A Streamlit multi-page app that forecasts the ENSO (El Niño–Southern
Oscillation) phase using classical statistical time-series modeling
(SARIMAX), a machine-learning classifier (Gradient Boosting), and a Markov
chain baseline — then blends all three into a single probability forecast.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Structure

```
enso_app/
├── app.py                              # Home page
├── utils.py                            # Shared data/model logic
├── requirements.txt
├── data/
│   └── enso_data.csv                   # Bundled ONI dataset (1950–2026)
└── pages/
    ├── 1_📊_Data_Explorer.py           # Historical patterns & seasonality
    ├── 2_📈_Statistical_Forecast.py    # SARIMAX model + diagnostics
    ├── 3_🤖_ML_Prediction.py           # Gradient Boosting classifier
    └── 4_🎯_Next_Season_Outlook.py     # Blended final forecast
```

## Notes

- The bundled dataset is the Oceanic Niño Index (ONI) — the 3-month running
  mean sea-surface-temperature anomaly NOAA uses to define ENSO phases
  (El Niño ≥ +0.5°C, La Niña ≤ −0.5°C).
- You can upload your own CSV (sidebar on the Home page) as long as it has
  the same columns: `date, TOTAL, ClimAdjust, ANOM, ANOM_trimester,
  ANOM_trimester_round, phase_trimester, phase_event`.
- Forecast horizon and method weights are adjustable directly in the app.
