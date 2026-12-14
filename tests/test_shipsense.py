"""Unit and smoke tests for ShipSense Modules 1, 2, 3, and Streamlit UI."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from src.copilot import (
    SAMPLE_MULTI_BID_CSV,
    SAMPLE_RFQS,
    analyze_multi_bid_csv,
    analyze_rfq_quote,
    parse_rfq_text_deterministic,
)
from src.model import (
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    FORBIDDEN_LEAKAGE_COLUMNS,
    load_model_artifact,
    predict_single_quote,
)
from src.sql_engine import (
    DEFAULT_DB_PATH,
    get_overview_kpis,
    lookup_lane_benchmark,
    parse_named_queries,
    run_named_query,
    run_readonly_sql,
)


def test_artifacts_exist_and_lightweight() -> None:
    db_size_mb = Path(DEFAULT_DB_PATH).stat().st_size / (1024 * 1024)
    model_size_mb = Path(DEFAULT_MODEL_PATH).stat().st_size / (1024 * 1024)
    assert db_size_mb < 6.0, f"DuckDB too large for Cloud: {db_size_mb:.2f} MB"
    assert model_size_mb < 5.0, f"Model too large for Cloud: {model_size_mb:.2f} MB"


def test_sql_benchmarks_and_readonly_guard() -> None:
    kpis = get_overview_kpis()
    assert int(kpis["total_loads"]) == 85410
    assert int(kpis["total_lanes"]) == 58

    queries = parse_named_queries()
    assert len(queries) == 5
    for name in queries:
        df = run_named_query(name)
        assert not df.empty, f"Named query {name} returned empty DataFrame"

    with pytest.raises(ValueError):
        run_readonly_sql("DROP TABLE shipments_fact;")

    with pytest.raises(ValueError):
        run_readonly_sql("SELECT 1; DELETE FROM routes;")


def test_lane_lookup_and_leak_free_model() -> None:
    assert not (set(FEATURE_COLUMNS) & FORBIDDEN_LEAKAGE_COLUMNS)

    artifact = load_model_artifact()
    lgb_m = artifact["metrics"]["lightgbm"]
    base_m = artifact["metrics"]["baseline"]
    assert lgb_m["r2"] > 0.90
    assert lgb_m["mae"] < base_m["mae"]

    bench = lookup_lane_benchmark("Chicago", "Los Angeles", load_type="Refrigerated", booking_type="Spot")
    assert bench["found"] is True
    pred = predict_single_quote(
        artifact,
        origin_city="Chicago",
        origin_state="IL",
        destination_city="Los Angeles",
        destination_state="CA",
        typical_distance_miles=float(bench["typical_distance_miles"]),
        typical_transit_days=int(bench["typical_transit_days"]),
        load_type="Refrigerated",
        booking_type="Spot",
        weight_lbs=38500.0,
    )
    assert pred.predicted_revenue > 1000.0
    assert len(pred.shap_contributions) == len(FEATURE_COLUMNS)


def test_rfq_deterministic_parser_and_copilot() -> None:
    parsed = parse_rfq_text_deterministic("Spot 53ft reefer DFW to NYC, 34k lbs, rate $4,450, 2 days")
    assert parsed.origin_city == "Dallas"
    assert parsed.destination_city == "New York"
    assert parsed.load_type == "Refrigerated"
    assert parsed.booking_type == "Spot"
    assert parsed.weight_lbs == 34000.0
    assert parsed.quoted_rate == 4450.0
    assert parsed.transit_days == 2

    # Verify all 4 built-in sample RFQs run cleanly in Demo Mode
    for txt in SAMPLE_RFQS.values():
        dec = analyze_rfq_quote(txt, api_key="")
        assert dec.lane_found is True
        assert dec.blended_fair_rate > 0
        assert dec.verdict in {
            "REJECT / RE-BID",
            "NEGOTIATE",
            "ACCEPT (COMPETITIVE)",
            "VERIFY SCOPE (BELOW FLOOR)",
        }

    # Verify multi-bid CSV analysis
    bids_df = analyze_multi_bid_csv(pd.read_csv(io.StringIO(SAMPLE_MULTI_BID_CSV)))
    assert len(bids_df) == 5
    assert "Verdict" in bids_df.columns


def test_streamlit_apptest_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 3
