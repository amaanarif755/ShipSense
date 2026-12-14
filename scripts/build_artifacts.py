"""Build compact pre-aggregated DuckDB and ML artifacts from data/raw/.

Run locally before pushing to GitHub:
    python scripts/build_artifacts.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DB_PATH = PROCESSED_DIR / "shipsense.duckdb"


def build_duckdb(raw_dir: Path = RAW_DIR, db_path: Path = DB_PATH) -> Path:
    """Compile raw CSVs (~60 MB) into a compact DuckDB database (<5 MB)."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    raw_sql = str(raw_dir).replace("\\", "/")

    con = duckdb.connect(str(db_path))
    try:
        # Dimension: routes (58 rows)
        con.execute(
            f"""
            CREATE TABLE routes AS
            SELECT
                route_id,
                origin_city,
                origin_state,
                destination_city,
                destination_state,
                CAST(typical_distance_miles AS INTEGER) AS typical_distance_miles,
                CAST(base_rate_per_mile AS FLOAT) AS base_rate_per_mile,
                CAST(fuel_surcharge_rate AS FLOAT) AS fuel_surcharge_rate,
                CAST(typical_transit_days AS SMALLINT) AS typical_transit_days
            FROM read_csv_auto('{raw_sql}/routes.csv');
            """
        )

        # Dimension: trucks (120 rows)
        con.execute(
            f"""
            CREATE TABLE trucks AS
            SELECT
                truck_id,
                CAST(unit_number AS INTEGER) AS unit_number,
                make,
                CAST(model_year AS SMALLINT) AS model_year,
                fuel_type,
                home_terminal,
                status
            FROM read_csv_auto('{raw_sql}/trucks.csv');
            """
        )

        # Pre-aggregated maintenance + safety summary per truck (120 rows)
        con.execute(
            f"""
            CREATE TABLE truck_maint_safety AS
            WITH maint AS (
                SELECT
                    truck_id,
                    COUNT(*) AS maintenance_events,
                    CAST(SUM(total_cost) AS FLOAT) AS total_maintenance_cost,
                    CAST(SUM(downtime_hours) AS FLOAT) AS total_downtime_hours
                FROM read_csv_auto('{raw_sql}/maintenance_records.csv')
                GROUP BY truck_id
            ),
            safety AS (
                SELECT
                    truck_id,
                    COUNT(*) AS safety_incidents,
                    SUM(CASE WHEN preventable_flag THEN 1 ELSE 0 END) AS preventable_incidents
                FROM read_csv_auto('{raw_sql}/safety_incidents.csv')
                GROUP BY truck_id
            )
            SELECT
                t.truck_id,
                COALESCE(m.maintenance_events, 0) AS maintenance_events,
                COALESCE(m.total_maintenance_cost, 0.0) AS total_maintenance_cost,
                COALESCE(m.total_downtime_hours, 0.0) AS total_downtime_hours,
                COALESCE(s.safety_incidents, 0) AS safety_incidents,
                COALESCE(s.preventable_incidents, 0) AS preventable_incidents
            FROM trucks t
            LEFT JOIN maint m ON t.truck_id = m.truck_id
            LEFT JOIN safety s ON t.truck_id = s.truck_id;
            """
        )

        # Compact unified fact table (85,410 rows, normalized & compact numeric types)
        con.execute(
            f"""
            CREATE TABLE shipments_fact AS
            WITH deliv AS (
                SELECT
                    load_id,
                    BOOL_OR(CASE WHEN event_type = 'Pickup' THEN on_time_flag END) AS pickup_on_time,
                    BOOL_OR(CASE WHEN event_type = 'Delivery' THEN on_time_flag END) AS delivery_on_time,
                    CAST(COALESCE(MAX(CASE WHEN event_type = 'Pickup' THEN detention_minutes END), 0) AS SMALLINT) AS pickup_detention_min,
                    CAST(COALESCE(MAX(CASE WHEN event_type = 'Delivery' THEN detention_minutes END), 0) AS SMALLINT) AS delivery_detention_min
                FROM read_csv_auto('{raw_sql}/delivery_events.csv')
                GROUP BY load_id
            ),
            fuel AS (
                SELECT
                    trip_id,
                    CAST(SUM(gallons) AS FLOAT) AS fuel_gallons_purchased,
                    CAST(SUM(total_cost) AS FLOAT) AS fuel_cost_usd
                FROM read_csv_auto('{raw_sql}/fuel_purchases.csv')
                GROUP BY trip_id
            )
            SELECT
                l.load_id,
                l.route_id,
                tr.truck_id,
                c.customer_type,
                l.load_date,
                l.load_type,
                l.booking_type,
                CAST(l.weight_lbs AS INTEGER) AS weight_lbs,
                CAST(l.pieces AS SMALLINT) AS pieces,
                CAST(l.revenue AS FLOAT) AS revenue,
                CAST(l.fuel_surcharge AS FLOAT) AS fuel_surcharge,
                CAST(l.accessorial_charges AS SMALLINT) AS accessorial_charges,
                CAST(tr.actual_distance_miles AS INTEGER) AS actual_distance_miles,
                CAST(tr.actual_duration_hours AS FLOAT) AS actual_duration_hours,
                CAST(tr.average_mpg AS FLOAT) AS average_mpg,
                CAST(tr.idle_time_hours AS FLOAT) AS idle_time_hours,
                COALESCE(d.pickup_on_time, FALSE) AS pickup_on_time,
                COALESCE(d.delivery_on_time, FALSE) AS delivery_on_time,
                COALESCE(d.pickup_detention_min, 0) AS pickup_detention_min,
                COALESCE(d.delivery_detention_min, 0) AS delivery_detention_min,
                CAST(COALESCE(f.fuel_gallons_purchased, tr.fuel_gallons_used) AS FLOAT) AS fuel_gallons_purchased,
                CAST(COALESCE(f.fuel_cost_usd, 0.0) AS FLOAT) AS fuel_cost_usd
            FROM read_csv_auto('{raw_sql}/loads.csv') l
            JOIN read_csv_auto('{raw_sql}/trips.csv') tr ON l.load_id = tr.load_id
            JOIN read_csv_auto('{raw_sql}/customers.csv') c ON l.customer_id = c.customer_id
            LEFT JOIN deliv d ON l.load_id = d.load_id
            LEFT JOIN fuel f ON tr.trip_id = f.trip_id;
            """
        )

        # Compact driver scorecard (150 rows) for operational visibility
        con.execute(
            f"""
            CREATE TABLE driver_scorecard AS
            SELECT
                d.driver_id,
                d.first_name || ' ' || d.last_name AS driver_name,
                d.home_terminal,
                CAST(d.years_experience AS SMALLINT) AS years_experience,
                CAST(SUM(m.trips_completed) AS INTEGER) AS trips_completed,
                CAST(SUM(m.total_miles) AS INTEGER) AS total_miles,
                CAST(ROUND(AVG(m.average_mpg), 2) AS FLOAT) AS avg_mpg,
                CAST(ROUND(100.0 * AVG(m.on_time_delivery_rate), 1) AS FLOAT) AS on_time_pct,
                CAST(ROUND(AVG(m.average_idle_hours), 2) AS FLOAT) AS avg_idle_hours
            FROM read_csv_auto('{raw_sql}/drivers.csv') d
            JOIN read_csv_auto('{raw_sql}/driver_monthly_metrics.csv') m ON d.driver_id = m.driver_id
            GROUP BY d.driver_id, driver_name, d.home_terminal, d.years_experience;
            """
        )

        con.execute("CHECKPOINT;")
        con.execute("VACUUM;")
    finally:
        con.close()

    size_mb = db_path.stat().st_size / (1024 * 1024)
    print(f"Built {db_path} ({size_mb:.2f} MB)")
    return db_path


def build_all() -> None:
    """Build DuckDB artifact and train/persist LightGBM + SHAP model artifact."""
    from src.model import DEFAULT_MODEL_PATH, train_and_save_model

    db_path = build_duckdb()
    summary = train_and_save_model(db_path=db_path, model_path=DEFAULT_MODEL_PATH)
    lgb_m = summary["metrics"]["lightgbm"]
    base_m = summary["metrics"]["baseline"]
    print(
        f"Built {DEFAULT_MODEL_PATH} ({summary['artifact_size_mb']:.2f} MB) | "
        f"Train={summary['train_rows']:,}, Test={summary['test_rows']:,}"
    )
    print(f"Baseline (2024): MAE=${base_m['mae']}, RMSE=${base_m['rmse']}, R2={base_m['r2']}")
    print(f"LightGBM (2024): MAE=${lgb_m['mae']}, RMSE=${lgb_m['rmse']}, R2={lgb_m['r2']}")


if __name__ == "__main__":
    build_all()
