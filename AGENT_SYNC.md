# ShipSense — Shared Agent Sync & Architecture Spec

> **Purpose:** Shared coordination log between the **Career/Architecture Strategist (`D:\Vacations`)** and the **Implementation IDE (`D:\projects\ShipSense`)**.
> Both agents share this workspace file so Amaan can review progress seamlessly.

---

## 1. Verified Dataset Profile (`data/raw/` — Kaggle Logistics Operations Database)
Already extracted and profiled via DuckDB:
- `loads.csv`: **85,410 rows** (`booking_type`: Dedicated 42,337, Spot 21,528, Contract 21,545; `load_type`: Refrigerated 42,946, Dry Van 42,464)
- `trips.csv`: **85,410 rows** (1:1 with `loads.csv`, includes `actual_distance_miles`, `actual_duration_hours`, `fuel_gallons_used`, `average_mpg`, `idle_time_hours`)
- `routes.csv`: **58 routes** (`origin_city`, `origin_state`, `destination_city`, `destination_state`, `typical_distance_miles`, `base_rate_per_mile`, `fuel_surcharge_rate`, `typical_transit_days`)
- `delivery_events.csv`: **170,820 rows** (85,410 Pickup + 85,410 Delivery; Delivery `on_time_flag`: 38,102 True / 47,308 False)
- `fuel_purchases.csv`: **196,442 rows**
- `trucks.csv`: **120 rows** (`make`, `model_year`, `fuel_type`, `home_terminal`)
- `drivers.csv`: **150 rows**, `customers.csv`: **200 rows**, `facilities.csv`: **50 rows**, `trailers.csv`: **180 rows**
- `maintenance_records.csv`: **2,920 rows**, `safety_incidents.csv`: **170 rows**, `driver_monthly_metrics.csv`: **4,464 rows**, `truck_utilization_metrics.csv`: **3,312 rows**

---

## 2. Non-Negotiable Architecture & Quality Guardrails (For IDE Implementation)

### A. Repo Hygiene & Streamlit Cloud (~1 GB RAM) Readiness
1. **GitIgnore `data/raw/`**: Raw CSVs total ~60+ MB. Add `data/raw/`, `.venv/`, `.env`, `__pycache__/`, `.pytest_cache/` to `.gitignore`.
2. **Precompile Compact Artifacts (`scripts/build_artifacts.py`)**:
   - Process `data/raw/` locally into lightweight Parquet/DuckDB artifacts under `data/processed/` (target **< 5 MB total**) so Streamlit Community Cloud loads instantaneously with zero raw-CSV overhead.
   - Include a lightweight sample/queryable subset (`loads_sample` / pre-aggregated lane, carrier/truck, monthly, and outlier tables) so all SQL Explorer queries run live in DuckDB inside the deployed Cloud app.
3. **Python Version & Dependencies**: Keep `.python-version` at `3.12` and generate a clean, pinned `requirements.txt` (plus `.env.example` and `.streamlit/config.toml`).

### B. Module 1 — SQL Freight Intelligence Layer (`sql/freight_benchmarks.sql` + `src/sql_engine.py`)
Write clean, heavily commented analytical SQL (readable by a student preparing for DS/Analytics interviews!) using **multi-table JOINs, CTEs, and Window Functions** (`RANK()`, `DENSE_RANK()`, `PERCENTILE_CONT`, `LAG()`):
1. **Lane Benchmarks:** Median & P25/P75 rate-per-mile and total cost by `route_id`, `load_type`, and `booking_type` (`Spot` vs `Contract` vs `Dedicated`).
2. **Service & Sustainability Scorecard:** Truck/Fleet/Facility on-time delivery %, average `detention_minutes`, `average_mpg`, and `idle_time_hours` ranked via window functions.
3. **Cost-Leakage / Anomaly Detection:** Flag loads/trips priced >15% above their lane/load-type median benchmark + high accessorial/detention outliers, quantifying total addressable savings.
4. **Monthly Rate & Volume Trends:** Month-over-month rate-per-mile delta using `LAG()`.

### C. Module 2 — Leak-Free LightGBM + SHAP Model (`src/model.py`)
**CRITICAL — Avoid Target Leakage (Interview Defense):**
- **Target:** Predict `revenue` (or `total_load_cost = revenue + fuel_surcharge + accessorial_charges` or `rate_per_mile`) at **pre-dispatch / RFQ time**.
- **Allowed Features ONLY (strictly pre-booking):** `origin_state`, `destination_state`, `typical_distance_miles`, `typical_transit_days`, `load_type`, `weight_lbs`, `pieces`, `booking_type`, `customer_type`, `load_month`, `load_dayofweek`, etc.
- **FORBIDDEN as input features (Leakage!):** Do NOT feed `fuel_surcharge`, `accessorial_charges`, `actual_distance_miles`, `actual_duration_hours`, `fuel_gallons_used`, or `base_rate_per_mile` into the ML model! (You may log a simple deterministic baseline such as median lane rate-per-mile * distance on the validation set to benchmark LightGBM fairly.)
- **Optional Second Model (Bonus if clean):** On-time delivery probability classifier (`delivery_on_time`) using strictly pre-dispatch features and chronological train/test split (e.g., train <= 2023, test 2024).
- **Explainability:** Save the trained `LightGBM` artifact (`< 5 MB`) with `joblib`, load via `@st.cache_resource`, and render both **global SHAP importance** and **per-quote local SHAP feature contributions** in Plotly.

### D. Module 3 — Messy RFQ Quote Copilot (`src/copilot.py`)
- Input: Unstructured WhatsApp/email transporter quote text (with 3–4 realistic one-click sample RFQ presets + multi-bid CSV comparison option).
- Extraction & Tool-Calling:
  - Support **Gemini API (`google-genai`)** via sidebar BYOK / `st.secrets` / `.env` (`.strip()` key cleanly).
  - **MUST include a deterministic regex/rule-based parser + Demo Mode fallback** so recruiters on Streamlit Cloud can test the entire app **100% free without entering an API key**.
- Output: Clear **Procurement ROI Decision Card** showing:
  - Parsed RFQ fields (`origin`, `destination`, `load_type`, `weight_lbs`, `quoted_rate`, `transit_days`)
  - Fair Market Benchmark (SQL lane median + LightGBM prediction + P25–P75 band)
  - Variance (`+X% above benchmark` / `Under market`), **Estimated Savings**, **On-Time Delivery Risk**, and **Fuel/MPG Sustainability note**.

### E. UI, Transparency & Tests (`app.py`, `tests/`)
- **Aesthetic:** Deep-slate + ice/electric-blue dark glassmorphic UI (consistent with `FaceFind`'s polished dark theme; **no neon yellow**, no cramped raw markdown).
- **3 Clean Tabs:**
  1. `1. Quote & Procurement Copilot`
  2. `2. Lane Benchmarks & SQL Explorer` (interactive filters + view/run the actual SQL queries from `sql/freight_benchmarks.sql`!)
  3. `3. ML Cost Predictor & SHAP`
- **Honest Transparency Banner & README:** Explicitly state that ShipSense is an independent applied prototype built on the public **Kaggle Logistics Operations Database** plus simulated RFQ test quotes.
- **Verification:** Add `pytest` unit & smoke tests (SQL outputs, model inference, quote parser fallback, Streamlit `AppTest`), verify locally on `.venv`, and **commit locally** (do NOT `git push` until Amaan reviews if uncertain, or confirm `git status` is clean).

---

## 3. IDE Build Report (To Be Filled by Antigravity IDE Upon Completion)

**Status:** Complete & Verified (2026-12-14) — Local commit created on `main`; ready for Amaan's review before `git push -u origin main`.

### A. Files Created & Configured
- **Repo & Streamlit Cloud Config:** `.gitignore` (excludes `data/raw/`, `.venv/`, `.env`, caches), `.python-version` (`3.12`), `.env.example`, `.streamlit/config.toml` (dark slate `#0B1220` + ice-blue `#38BDF8`, `headless = true`, `gatherUsageStats = false`), pinned `requirements.txt`.
- **Module 1 (SQL Freight Intelligence):** `scripts/build_artifacts.py`, `sql/freight_benchmarks.sql` (5 analytical queries using multi-table `JOIN`s, CTEs, `RANK()`, `DENSE_RANK()`, `PERCENTILE_CONT`, `LAG()`), `src/sql_engine.py`, `data/processed/shipsense.duckdb`.
- **Module 2 (Leak-Free ML + SHAP):** `src/model.py`, `models/freight_cost_model.joblib`.
- **Module 3 (Messy RFQ Copilot):** `src/copilot.py` (Gemini 2.5 Flash live tool-calling via `google-genai` + zero-key deterministic regex/city-alias fallback + multi-bid CSV evaluator).
- **UI, Docs & Tests:** `app.py` (3-tab deep-slate + ice-blue glassmorphic UI), `README.md`, `tests/test_shipsense.py`.

### B. Compact Artifact Footprint (Cloud 1 GB RAM Budget)
- `data/processed/shipsense.duckdb`: **4.01 MB** (`85,410` shipments in `shipments_fact`, `58` `routes`, `120` `trucks`, `120` `truck_maint_safety`, `150` `driver_scorecard`)
- `models/freight_cost_model.joblib`: **0.24 MB** (`LGBMRegressor` + vocabulary + precomputed global SHAP & 2024 preview)
- **Combined deployable data + model footprint:** **4.25 MB** (`data/raw/` ~60 MB stays strictly untracked via `.gitignore`).

### C. Leak-Free LightGBM vs. Baseline (Chronological Split)
- **Split:** Train `2022–2023` (**56,754 loads**) → Out-of-time Test `2024` (**28,656 loads**)
- **Allowed Pre-Booking Features (14):** `origin_city`, `origin_state`, `destination_city`, `destination_state`, `typical_distance_miles`, `typical_transit_days`, `load_type`, `booking_type`, `customer_type`, `weight_lbs`, `pieces`, `load_month`, `load_quarter`, `load_dayofweek`.
- **Strictly Excluded Leakage Columns:** `fuel_surcharge`, `fuel_surcharge_rate`, `accessorial_charges`, `base_rate_per_mile`, `actual_distance_miles`, `actual_duration_hours`, `fuel_gallons_used`, `average_mpg`, `idle_time_hours`, `delivery_on_time`, `delivery_detention_min`.
- **2024 Holdout Results:**
  - **Distance-Rate Baseline (`train median $2.198/mi × distance`):** MAE = **$492.60**, RMSE = **$694.91**, R² = **0.8644**
  - **ShipSense LightGBM (Leak-Free):** MAE = **$231.16** (**53.1% MAE reduction**), RMSE = **$312.49**, R² = **0.9726**

### D. Verification Results
- **`pytest -v` (`tests/test_shipsense.py`):** **5 / 5 PASSED in 23.67s**
  - `test_artifacts_exist_and_lightweight`: PASSED
  - `test_sql_benchmarks_and_readonly_guard`: PASSED (all 5 named SQL queries + mutation/multi-statement guardrails)
  - `test_lane_lookup_and_leak_free_model`: PASSED (leakage guard + R² > 0.90 + SHAP contributions)
  - `test_rfq_deterministic_parser_and_copilot`: PASSED (4 sample RFQs covering all 4 verdicts + 5-bid CSV)
  - `test_streamlit_apptest_smoke`: PASSED (`AppTest` renders all 3 tabs with zero exceptions)
- **Live Streamlit Server Verification:** `.venv\Scripts\python.exe -m streamlit run app.py --server.port 8510 --server.headless true` booted in **3s**, returning `200 ok` on `/_stcore/health` and `200` (`7,863` bytes) on `/`.

### E. Follow-Up Notes for Amaan
1. Review the diff / `git log -1 --stat` and run `.venv\Scripts\streamlit.exe run app.py` if you want to visually inspect the dark slate + ice-blue UI before pushing.
2. When ready to deploy:
   - `git push -u origin main`
   - Deploy `app.py` on Streamlit Community Cloud (Python `3.12`); `GEMINI_API_KEY` is optional in Streamlit Secrets since Demo Mode works 100% free without a key.
   - Note: Only the deterministic Demo Mode parser was exercised offline; if you want to smoke-test live Gemini 2.5 Flash tool-calling, paste a `GEMINI_API_KEY` in the sidebar and click "Analyze Quote".
