-- =============================================================================
-- ShipSense — Module 1: Analytical Freight Intelligence SQL Layer (DuckDB)
-- =============================================================================
-- Purpose:
--   Production-grade analytical queries powering Lane Benchmarking, Carrier &
--   Fleet On-Time/Fuel Scorecards, Cost-Leakage Detection, and MoM Trends.
--   Uses multi-table JOINs, CTEs, and Window Functions (RANK, DENSE_RANK,
--   PERCENTILE_CONT, LAG) over compact DuckDB tables compiled from the
--   Kaggle Logistics Operations Database (85,410 loads & trips, 2022-2024).
-- =============================================================================


-- @name: lane_rate_benchmarks
-- @title: Lane Rate/Mile & Transit Benchmarks (Spot vs Dedicated vs Contract)
-- @description: Computes median, P25, P75, P90 rate/mile, total cost, transit hours, and lane cost rank across all 58 OD lanes by booking_type.
WITH shipment_enriched AS (
    SELECT
        r.route_id,
        r.origin_city || ', ' || r.origin_state AS origin,
        r.destination_city || ', ' || r.destination_state AS destination,
        r.origin_city || ' -> ' || r.destination_city AS lane_name,
        r.typical_distance_miles,
        r.typical_transit_days,
        s.load_type,
        s.booking_type,
        s.revenue,
        s.fuel_surcharge,
        s.accessorial_charges,
        (s.revenue + s.fuel_surcharge + s.accessorial_charges) AS total_load_cost,
        s.revenue / NULLIF(r.typical_distance_miles, 0) AS rate_per_mile,
        (s.revenue + s.fuel_surcharge + s.accessorial_charges) / NULLIF(r.typical_distance_miles, 0) AS all_in_rpm,
        s.actual_duration_hours,
        s.delivery_on_time,
        s.delivery_detention_min,
        s.average_mpg
    FROM shipments_fact s
    JOIN routes r
        ON s.route_id = r.route_id
),
lane_agg AS (
    SELECT
        route_id,
        lane_name,
        origin,
        destination,
        typical_distance_miles,
        typical_transit_days,
        booking_type,
        COUNT(*) AS load_count,
        ROUND(AVG(rate_per_mile), 3) AS avg_rate_per_mile,
        ROUND(PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY rate_per_mile), 3) AS p25_rate_per_mile,
        ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY rate_per_mile), 3) AS median_rate_per_mile,
        ROUND(PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY rate_per_mile), 3) AS p75_rate_per_mile,
        ROUND(PERCENTILE_CONT(0.90) WITHIN GROUP (ORDER BY rate_per_mile), 3) AS p90_rate_per_mile,
        ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY revenue), 2) AS median_revenue,
        ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY total_load_cost), 2) AS median_all_in_cost,
        ROUND(AVG(actual_duration_hours), 1) AS avg_transit_hours,
        ROUND(100.0 * AVG(CASE WHEN delivery_on_time THEN 1.0 ELSE 0.0 END), 1) AS on_time_delivery_pct,
        ROUND(AVG(delivery_detention_min), 1) AS avg_detention_min,
        ROUND(AVG(average_mpg), 2) AS avg_mpg
    FROM shipment_enriched
    GROUP BY
        route_id, lane_name, origin, destination,
        typical_distance_miles, typical_transit_days, booking_type
)
SELECT
    *,
    RANK() OVER (
        PARTITION BY booking_type
        ORDER BY median_rate_per_mile DESC
    ) AS rpm_rank_within_booking,
    DENSE_RANK() OVER (
        ORDER BY load_count DESC
    ) AS volume_density_rank
FROM lane_agg
ORDER BY load_count DESC, median_rate_per_mile DESC;


-- @name: spot_vs_dedicated_spread
-- @title: Spot vs Dedicated Booking Spread by Lane
-- @description: Pivots Spot vs Dedicated rate/mile, total cost, and service SLA per lane using CTEs and window ranking.
WITH by_booking AS (
    SELECT
        r.route_id,
        r.origin_city || ' -> ' || r.destination_city AS lane_name,
        r.typical_distance_miles,
        s.booking_type,
        COUNT(*) AS loads,
        PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY s.revenue / NULLIF(r.typical_distance_miles, 0)) AS med_rpm,
        PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY s.revenue + s.fuel_surcharge + s.accessorial_charges) AS med_total_cost,
        AVG(CASE WHEN s.delivery_on_time THEN 100.0 ELSE 0.0 END) AS on_time_pct,
        AVG(s.actual_duration_hours) AS avg_hours
    FROM shipments_fact s
    JOIN routes r ON s.route_id = r.route_id
    WHERE s.booking_type IN ('Spot', 'Dedicated', 'Contract')
    GROUP BY r.route_id, lane_name, r.typical_distance_miles, s.booking_type
),
pivoted AS (
    SELECT
        route_id,
        lane_name,
        typical_distance_miles,
        SUM(loads) AS total_loads,
        ROUND(MAX(CASE WHEN booking_type = 'Spot' THEN med_rpm END), 3) AS spot_median_rpm,
        ROUND(MAX(CASE WHEN booking_type = 'Dedicated' THEN med_rpm END), 3) AS dedicated_median_rpm,
        ROUND(MAX(CASE WHEN booking_type = 'Contract' THEN med_rpm END), 3) AS contract_median_rpm,
        ROUND(MAX(CASE WHEN booking_type = 'Spot' THEN med_total_cost END), 2) AS spot_median_cost,
        ROUND(MAX(CASE WHEN booking_type = 'Dedicated' THEN med_total_cost END), 2) AS dedicated_median_cost,
        ROUND(MAX(CASE WHEN booking_type = 'Spot' THEN on_time_pct END), 1) AS spot_ontime_pct,
        ROUND(MAX(CASE WHEN booking_type = 'Dedicated' THEN on_time_pct END), 1) AS dedicated_ontime_pct
    FROM by_booking
    GROUP BY route_id, lane_name, typical_distance_miles
)
SELECT
    *,
    ROUND(
        100.0 * (spot_median_rpm - dedicated_median_rpm) / NULLIF(dedicated_median_rpm, 0),
        2
    ) AS spot_vs_dedicated_pct,
    RANK() OVER (
        ORDER BY (spot_median_rpm - dedicated_median_rpm) / NULLIF(dedicated_median_rpm, 0) DESC
    ) AS spot_premium_rank
FROM pivoted
ORDER BY ABS(spot_vs_dedicated_pct) DESC;


-- @name: fleet_ontime_fuel_scorecard
-- @title: Fleet & Equipment On-Time SLA, Detention & Fuel MPG Scorecard
-- @description: Joins shipments_fact with trucks and pre-aggregated maintenance/safety metrics to rank fleet assets via DENSE_RANK.
WITH truck_ops AS (
    SELECT
        t.truck_id,
        t.unit_number,
        t.make,
        t.model_year,
        t.home_terminal,
        COUNT(*) AS completed_trips,
        SUM(s.actual_distance_miles) AS total_miles,
        ROUND(100.0 * AVG(CASE WHEN s.pickup_on_time THEN 1.0 ELSE 0.0 END), 1) AS pickup_ontime_pct,
        ROUND(100.0 * AVG(CASE WHEN s.delivery_on_time THEN 1.0 ELSE 0.0 END), 1) AS delivery_ontime_pct,
        ROUND(AVG(s.pickup_detention_min + s.delivery_detention_min), 1) AS avg_total_detention_min,
        ROUND(AVG(s.average_mpg), 2) AS avg_mpg,
        ROUND(AVG(s.idle_time_hours), 2) AS avg_idle_hours,
        ROUND(SUM(s.revenue) / NULLIF(SUM(s.actual_distance_miles), 0), 3) AS realized_rpm
    FROM shipments_fact s
    JOIN trucks t ON s.truck_id = t.truck_id
    GROUP BY t.truck_id, t.unit_number, t.make, t.model_year, t.home_terminal
)
SELECT
    o.*,
    COALESCE(m.maintenance_events, 0) AS maintenance_events,
    ROUND(COALESCE(m.total_maintenance_cost, 0.0), 2) AS total_maintenance_cost,
    COALESCE(m.safety_incidents, 0) AS safety_incidents,
    DENSE_RANK() OVER (ORDER BY o.avg_mpg DESC) AS mpg_efficiency_rank,
    RANK() OVER (ORDER BY o.delivery_ontime_pct DESC, o.avg_total_detention_min ASC) AS sla_reliability_rank
FROM truck_ops o
LEFT JOIN truck_maint_safety m ON o.truck_id = m.truck_id
ORDER BY o.avg_mpg DESC, o.delivery_ontime_pct DESC;


-- @name: cost_leakage_flags
-- @title: Cost-Leakage & Accessorial Spike Detection (>15% Over Median)
-- @description: Identifies loads priced >15% above their lane + load_type + booking_type median revenue/total cost or with accessorial spikes (>= $150).
WITH lane_baselines AS (
    SELECT
        route_id,
        load_type,
        booking_type,
        PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY revenue) AS median_revenue,
        PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY revenue + fuel_surcharge + accessorial_charges) AS median_total_cost,
        PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY accessorial_charges) AS median_accessorial
    FROM shipments_fact
    GROUP BY route_id, load_type, booking_type
),
scored_loads AS (
    SELECT
        s.load_id,
        s.load_date,
        r.origin_city || ' -> ' || r.destination_city AS lane_name,
        r.typical_distance_miles,
        s.load_type,
        s.booking_type,
        ROUND(s.revenue, 2) AS revenue,
        ROUND(b.median_revenue, 2) AS lane_median_revenue,
        ROUND(s.accessorial_charges, 2) AS accessorial_charges,
        ROUND(s.revenue + s.fuel_surcharge + s.accessorial_charges, 2) AS total_load_cost,
        ROUND(b.median_total_cost, 2) AS lane_median_total_cost,
        ROUND(100.0 * (s.revenue - b.median_revenue) / NULLIF(b.median_revenue, 0), 2) AS rev_variance_pct,
        ROUND(
            100.0 * ((s.revenue + s.fuel_surcharge + s.accessorial_charges) - b.median_total_cost)
            / NULLIF(b.median_total_cost, 0),
            2
        ) AS total_variance_pct,
        ROUND(
            GREATEST(
                0.0,
                (s.revenue + s.fuel_surcharge + s.accessorial_charges) - b.median_total_cost
            ),
            2
        ) AS excess_cost_usd,
        s.delivery_detention_min,
        CASE
            WHEN s.revenue > 1.15 * b.median_revenue AND s.accessorial_charges >= 150
                THEN 'Rate >15% + Accessorial Spike'
            WHEN s.revenue > 1.15 * b.median_revenue
                THEN 'Linehaul >15% Above Median'
            WHEN (s.revenue + s.fuel_surcharge + s.accessorial_charges) > 1.15 * b.median_total_cost
                THEN 'All-In Cost >15% Above Median'
            ELSE 'Accessorial / Detention Spike'
        END AS leakage_reason
    FROM shipments_fact s
    JOIN routes r ON s.route_id = r.route_id
    JOIN lane_baselines b
        ON s.route_id = b.route_id
       AND s.load_type = b.load_type
       AND s.booking_type = b.booking_type
)
SELECT
    *,
    RANK() OVER (ORDER BY excess_cost_usd DESC) AS leakage_severity_rank
FROM scored_loads
WHERE rev_variance_pct > 15.0
   OR total_variance_pct > 15.0
   OR (accessorial_charges >= 200 AND total_variance_pct > 10.0)
ORDER BY excess_cost_usd DESC
LIMIT 500;


-- @name: monthly_rate_momentum
-- @title: Monthly Freight Rate & Volume Momentum (LAG Window)
-- @description: Tracks monthly network rate/mile, load volume, on-time %, and MoM rate delta using LAG().
WITH monthly_base AS (
    SELECT
        DATE_TRUNC('month', s.load_date)::DATE AS month_start,
        COUNT(*) AS load_volume,
        ROUND(SUM(s.revenue), 2) AS total_revenue,
        ROUND(AVG(s.revenue / NULLIF(r.typical_distance_miles, 0)), 3) AS avg_rate_per_mile,
        ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY s.revenue / NULLIF(r.typical_distance_miles, 0)), 3) AS median_rate_per_mile,
        ROUND(100.0 * AVG(CASE WHEN s.delivery_on_time THEN 1.0 ELSE 0.0 END), 1) AS on_time_delivery_pct,
        ROUND(AVG(s.average_mpg), 2) AS avg_mpg
    FROM shipments_fact s
    JOIN routes r ON s.route_id = r.route_id
    GROUP BY DATE_TRUNC('month', s.load_date)::DATE
)
SELECT
    month_start,
    load_volume,
    total_revenue,
    avg_rate_per_mile,
    median_rate_per_mile,
    LAG(avg_rate_per_mile, 1) OVER (ORDER BY month_start) AS prev_month_rpm,
    ROUND(
        100.0 * (avg_rate_per_mile - LAG(avg_rate_per_mile, 1) OVER (ORDER BY month_start))
        / NULLIF(LAG(avg_rate_per_mile, 1) OVER (ORDER BY month_start), 0),
        2
    ) AS mom_rpm_change_pct,
    on_time_delivery_pct,
    avg_mpg
FROM monthly_base
ORDER BY month_start;
