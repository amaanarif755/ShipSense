"""Module 1: DuckDB SQL Freight Intelligence Layer.

Loads the compact pre-built DuckDB artifact (`data/processed/shipsense.duckdb`),
parses named analytical queries from `sql/freight_benchmarks.sql`, and provides
read-only SQL execution plus lane/efficiency lookup helpers for Modules 2 & 3.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "data" / "processed" / "shipsense.duckdb"
DEFAULT_SQL_PATH = ROOT_DIR / "sql" / "freight_benchmarks.sql"

FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|COPY|EXPORT|IMPORT|PRAGMA|CALL|INSTALL|LOAD)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NamedQuery:
    """Metadata and SQL text for a named query in sql/freight_benchmarks.sql."""

    name: str
    title: str
    description: str
    sql: str


def get_connection(db_path: Path | str = DEFAULT_DB_PATH, read_only: bool = True) -> duckdb.DuckDBPyConnection:
    """Return a DuckDB connection to the processed ShipSense database."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(
            f"DuckDB database not found at {path}. Run `python scripts/build_artifacts.py` first."
        )
    return duckdb.connect(str(path), read_only=read_only)


def parse_named_queries(sql_path: Path | str = DEFAULT_SQL_PATH) -> dict[str, NamedQuery]:
    """Parse `-- @name:` blocks from `sql/freight_benchmarks.sql` into NamedQuery objects."""
    text = Path(sql_path).read_text(encoding="utf-8")
    pattern = re.compile(
        r"--\s*@name:\s*(?P<name>[a-zA-Z0-9_]+)\s*\n"
        r"(?:--\s*@title:\s*(?P<title>[^\n]*)\n)?"
        r"(?:--\s*@description:\s*(?P<desc>[^\n]*)\n)?"
        r"(?P<body>.*?)(?=(?:--\s*@name:)|\Z)",
        re.DOTALL,
    )
    queries: dict[str, NamedQuery] = {}
    for match in pattern.finditer(text):
        name = match.group("name").strip()
        title = (match.group("title") or name).strip()
        desc = (match.group("desc") or "").strip()
        body = match.group("body").strip()
        queries[name] = NamedQuery(name=name, title=title, description=desc, sql=body)
    return queries


def run_named_query(
    name: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    sql_path: Path | str = DEFAULT_SQL_PATH,
) -> pd.DataFrame:
    """Execute a named analytical query from `sql/freight_benchmarks.sql`."""
    queries = parse_named_queries(sql_path)
    if name not in queries:
        raise KeyError(f"Query '{name}' not found in {sql_path}. Available: {list(queries)}")
    with get_connection(db_path=db_path, read_only=True) as con:
        return con.execute(queries[name].sql).df()


def run_readonly_sql(
    sql: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    limit: int = 1000,
) -> pd.DataFrame:
    """Validate and run a user-supplied read-only SELECT/WITH SQL query."""
    cleaned = sql.strip().rstrip(";")
    if not cleaned:
        raise ValueError("SQL query is empty.")
    # Strip single-line comments before validating statement type
    no_comments = re.sub(r"--[^\n]*", "", cleaned).strip()
    if not re.match(r"^(SELECT|WITH|EXPLAIN|SHOW|DESCRIBE)\b", no_comments, re.IGNORECASE):
        raise ValueError("Only read-only SELECT / WITH queries are permitted in SQL Explorer.")
    if FORBIDDEN_SQL_KEYWORDS.search(no_comments):
        raise ValueError("Mutation or administrative SQL statements are blocked in read-only mode.")
    if ";" in no_comments:
        raise ValueError("Multiple SQL statements are not permitted in a single query.")

    with get_connection(db_path=db_path, read_only=True) as con:
        df = con.execute(cleaned).df()
    if len(df) > limit:
        return df.head(limit)
    return df


def get_overview_kpis(db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Return high-level network KPIs across all shipments and lanes."""
    sql = """
    SELECT
        COUNT(*) AS total_loads,
        COUNT(DISTINCT s.route_id) AS total_lanes,
        ROUND(SUM(s.revenue + s.fuel_surcharge + s.accessorial_charges), 2) AS total_freight_spend,
        ROUND(AVG(s.revenue / NULLIF(r.typical_distance_miles, 0)), 3) AS avg_rate_per_mile,
        ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY s.revenue / NULLIF(r.typical_distance_miles, 0)), 3) AS median_rate_per_mile,
        ROUND(100.0 * AVG(CASE WHEN s.delivery_on_time THEN 1.0 ELSE 0.0 END), 1) AS on_time_delivery_pct,
        ROUND(AVG(s.delivery_detention_min), 1) AS avg_delivery_detention_min,
        ROUND(AVG(s.average_mpg), 2) AS avg_fleet_mpg
    FROM shipments_fact s
    JOIN routes r ON s.route_id = r.route_id
    """
    with get_connection(db_path=db_path, read_only=True) as con:
        row = con.execute(sql).fetchdf().iloc[0].to_dict()
    return {k: (float(v) if hasattr(v, "item") else v) for k, v in row.items()}


def list_lanes(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return the 58 distinct OD lanes with metadata."""
    sql = """
    SELECT
        route_id,
        origin_city,
        origin_state,
        destination_city,
        destination_state,
        origin_city || ' -> ' || destination_city AS lane_name,
        typical_distance_miles,
        typical_transit_days,
        base_rate_per_mile,
        fuel_surcharge_rate
    FROM routes
    ORDER BY origin_city, destination_city
    """
    with get_connection(db_path=db_path, read_only=True) as con:
        return con.execute(sql).df()


def lookup_lane_benchmark(
    origin_city: str,
    destination_city: str,
    load_type: str | None = None,
    booking_type: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Look up SQL benchmarks and on-time/fuel efficiency for a specific OD city pair.

    Uses case-insensitive partial matching on city names and falls back gracefully
    across booking_type/load_type granularity when exact slice filters are absent.
    """
    with get_connection(db_path=db_path, read_only=True) as con:
        route_df = con.execute(
            """
            SELECT route_id, origin_city, origin_state, destination_city, destination_state,
                   typical_distance_miles, typical_transit_days
            FROM routes
            WHERE LOWER(origin_city) LIKE LOWER(?)
              AND LOWER(destination_city) LIKE LOWER(?)
            LIMIT 1
            """,
            [f"%{origin_city.strip()}%", f"%{destination_city.strip()}%"],
        ).df()

        if route_df.empty:
            return {"found": False, "origin_city": origin_city, "destination_city": destination_city}

        route = route_df.iloc[0].to_dict()
        route_id = route["route_id"]

        filters = ["s.route_id = ?"]
        params: list[Any] = [route_id]
        if load_type and load_type.lower() in {"dry van", "refrigerated"}:
            norm_lt = "Refrigerated" if "refrig" in load_type.lower() else "Dry Van"
            filters.append("s.load_type = ?")
            params.append(norm_lt)
        if booking_type and booking_type.lower() in {"spot", "dedicated", "contract"}:
            filters.append("LOWER(s.booking_type) = LOWER(?)")
            params.append(booking_type)

        where_clause = " AND ".join(filters)
        stats_sql = f"""
        SELECT
            COUNT(*) AS sample_size,
            ROUND(PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY s.revenue), 2) AS p25_revenue,
            ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY s.revenue), 2) AS median_revenue,
            ROUND(PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY s.revenue), 2) AS p75_revenue,
            ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY s.revenue + s.fuel_surcharge + s.accessorial_charges), 2) AS median_all_in_cost,
            ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY s.revenue / NULLIF(r.typical_distance_miles, 0)), 3) AS median_rate_per_mile,
            ROUND(AVG(s.actual_duration_hours), 1) AS avg_transit_hours,
            ROUND(100.0 * AVG(CASE WHEN s.delivery_on_time THEN 1.0 ELSE 0.0 END), 1) AS on_time_delivery_pct,
            ROUND(AVG(s.delivery_detention_min), 1) AS avg_delivery_detention_min,
            ROUND(AVG(s.average_mpg), 2) AS avg_mpg,
            ROUND(AVG(s.fuel_surcharge), 2) AS avg_fuel_surcharge,
            ROUND(AVG(s.accessorial_charges), 2) AS avg_accessorial
        FROM shipments_fact s
        JOIN routes r ON s.route_id = r.route_id
        WHERE {where_clause}
        """
        stats_df = con.execute(stats_sql, params).df()
        row = stats_df.iloc[0].to_dict()

        # Also fetch Spot vs Dedicated breakdown for the route
        split_df = con.execute(
            """
            SELECT
                s.booking_type,
                COUNT(*) AS loads,
                ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY s.revenue), 2) AS median_revenue,
                ROUND(PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY s.revenue / NULLIF(r.typical_distance_miles, 0)), 3) AS median_rpm,
                ROUND(100.0 * AVG(CASE WHEN s.delivery_on_time THEN 1.0 ELSE 0.0 END), 1) AS on_time_pct
            FROM shipments_fact s
            JOIN routes r ON s.route_id = r.route_id
            WHERE s.route_id = ?
            GROUP BY s.booking_type
            ORDER BY median_revenue
            """,
            [route_id],
        ).df()

    result = {
        "found": True,
        **route,
        "lane_name": f"{route['origin_city']} -> {route['destination_city']}",
        "filter_load_type": load_type or "All",
        "filter_booking_type": booking_type or "All",
        **{k: (float(v) if hasattr(v, "item") else v) for k, v in row.items()},
        "booking_breakdown": split_df.to_dict(orient="records"),
    }
    return result
