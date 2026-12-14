# ShipSense — Freight Benchmarking, Lane Cost Prediction & AI Procurement Copilot

ShipSense is an applied freight intelligence and procurement decision-support prototype built for lane benchmarking, leak-free freight cost prediction, and unstructured carrier quote auditing—designed for instant deployment on **Streamlit Community Cloud** under a 1 GB RAM budget.

> **Data Transparency & Attribution:** ShipSense is an independent applied prototype built on the public **Kaggle Logistics Operations Database** (85,410 loads & trips across 58 US lanes, 2022–2024) paired with **simulated WhatsApp/email RFQ test quotes** and multi-bid carrier tenders.

---

## 3-Module Architecture

### 1. SQL Freight Intelligence Layer (`sql/freight_benchmarks.sql`, `src/sql_engine.py`)
- Compiles ~60 MB of raw logistics CSVs into a compact **4.01 MB** `data/processed/shipsense.duckdb` database (`shipments_fact`, `routes`, `trucks`, `truck_maint_safety`, `driver_scorecard`).
- Executes heavily commented DuckDB analytical SQL using **multi-table JOINs, CTEs, and window functions** (`RANK()`, `DENSE_RANK()`, `PERCENTILE_CONT`, `LAG()`):
  - **Lane Rate/Mile & Transit Benchmarks** (`Spot` vs. `Dedicated` vs. `Contract` booking spreads)
  - **Fleet On-Time SLA, Detention & Fuel MPG Scorecard** (pickup/delivery `on_time_flag`, detention minutes, maintenance & safety rollups)
  - **Cost-Leakage Flags** (loads >15% above lane-booking median revenue/all-in cost or accessorial spikes)
  - **Monthly Rate & Volume Momentum** (MoM $/mile delta via `LAG()`)

### 2. Leak-Free ML Cost Predictor & SHAP (`src/model.py`, `models/freight_cost_model.joblib`)
- Trains a `LightGBMRegressor` (**0.24 MB** compressed artifact) strictly on **pre-booking / RFQ-time features** (`origin_city`, `origin_state`, `destination_city`, `destination_state`, `typical_distance_miles`, `typical_transit_days`, `load_type`, `booking_type`, `customer_type`, `weight_lbs`, `pieces`, `load_month`, `load_quarter`, `load_dayofweek`).
- Explicitly excludes all post-dispatch / leakage fields (`fuel_surcharge`, `accessorial_charges`, `base_rate_per_mile`, `actual_distance_miles`, `actual_duration_hours`, `fuel_gallons_used`, `average_mpg`).
- Evaluated on a strict chronological split (**Train: 2022–2023 [56,754 loads] → Test: 2024 [28,656 loads]**):

| Model (2024 Out-of-Time Holdout) | MAE ($) | RMSE ($) | R² |
|---|---:|---:|---:|
| Distance-Rate Baseline (`train median $/mi × distance`) | \$492.60 | \$694.91 | 0.8644 |
| **ShipSense LightGBM (Leak-Free)** | **\$231.16** | **\$312.49** | **0.9726** |

- Exposes interactive **Global SHAP** importance and **Local SHAP** per-quote USD waterfall attributions via `@st.cache_resource`.

### 3. Messy RFQ Quote Analyzer & Procurement Copilot (`src/copilot.py`)
- Accepts unstructured WhatsApp/email carrier quotes, built-in sample RFQ presets, or multi-bid carrier CSV uploads.
- Supports **Gemini 2.5 Flash tool-calling** (`google-genai` via sidebar BYOK, `st.secrets`, or `.env`) **plus a zero-key deterministic Demo Mode fallback** (regex + hub-city resolution + DuckDB + LightGBM).
- Outputs an **ROI Procurement Decision Card** featuring quoted vs. blended fair market rate, `% variance`, verdict (`ACCEPT`, `NEGOTIATE`, `REJECT / RE-BID`, `VERIFY SCOPE`), estimated dollar savings, on-time & detention risk, and fuel/MPG efficiency context.

---

## Quickstart (Local)

```bash
# 1. Activate environment and install dependencies
pip install -r requirements.txt

# 2. (Optional, only if rebuilding from data/raw/)
python scripts/build_artifacts.py

# 3. Run unit & smoke tests
pytest -v

# 4. Launch Streamlit app
streamlit run app.py
```

## Deploying Free to Streamlit Community Cloud

1. Push this repository (excluding `data/raw/`, which is `.gitignore`d) to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), point to `app.py` with Python `3.12` (`.python-version`).
3. Optional: add `GEMINI_API_KEY = "..."` in Streamlit Cloud Secrets to enable live Gemini tool-calling by default—or leave blank so anyone can test immediately in **Demo Mode**.
