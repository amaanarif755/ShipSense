"""Module 3: Messy RFQ Quote Analyzer & AI Procurement Copilot.

Supports two execution modes:
1. Gemini Tool-Calling (`google-genai`) via sidebar BYOK / `st.secrets` / `.env`
   using real DuckDB SQL benchmark and LightGBM prediction tools.
2. Deterministic Demo Mode fallback (zero API key required) using regex +
   city/hub resolution, DuckDB SQL benchmarks, and LightGBM fair-rate inference.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from src.model import DEFAULT_MODEL_PATH, load_model_artifact, predict_single_quote
from src.sql_engine import DEFAULT_DB_PATH, get_connection, list_lanes, lookup_lane_benchmark

CITY_ALIASES: dict[str, str] = {
    "atl": "Atlanta",
    "atlanta": "Atlanta",
    "clt": "Charlotte",
    "charlotte": "Charlotte",
    "chi": "Chicago",
    "ord": "Chicago",
    "chicago": "Chicago",
    "cmh": "Columbus",
    "columbus": "Columbus",
    "dal": "Dallas",
    "dfw": "Dallas",
    "dallas": "Dallas",
    "den": "Denver",
    "denver": "Denver",
    "dtw": "Detroit",
    "detroit": "Detroit",
    "hou": "Houston",
    "iah": "Houston",
    "houston": "Houston",
    "ind": "Indianapolis",
    "indy": "Indianapolis",
    "indianapolis": "Indianapolis",
    "kc": "Kansas City",
    "mci": "Kansas City",
    "kansas city": "Kansas City",
    "las": "Las Vegas",
    "vegas": "Las Vegas",
    "las vegas": "Las Vegas",
    "la": "Los Angeles",
    "lax": "Los Angeles",
    "los angeles": "Los Angeles",
    "mem": "Memphis",
    "memphis": "Memphis",
    "mia": "Miami",
    "miami": "Miami",
    "msp": "Minneapolis",
    "minneapolis": "Minneapolis",
    "ny": "New York",
    "nyc": "New York",
    "new york": "New York",
    "phl": "Philadelphia",
    "philly": "Philadelphia",
    "philadelphia": "Philadelphia",
    "phx": "Phoenix",
    "phoenix": "Phoenix",
    "pdx": "Portland",
    "portland": "Portland",
    "sea": "Seattle",
    "seattle": "Seattle",
}

SAMPLE_RFQS: dict[str, str] = {
    "WhatsApp — Chicago -> LA Reefer (Overpriced Spot)": (
        "Hey boss, spot rate available today: Chicago, IL -> Los Angeles, CA. "
        "53ft Reefer (Refrigerated), 38,500 lbs, 18 pallets. "
        "All-in quote $6,150. Transit 3 days. Let me know in 30 mins!"
    ),
    "Email — Dallas -> New York Dry Van (Moderate / Negotiable)": (
        "Subject: Freight Quote DFW to NYC\n"
        "Hi Procurement Team,\n"
        "We can cover your Dry Van load from Dallas to New York at $4,350 linehaul. "
        "Weight: 29,000 lbs | Booking: Spot | Est. transit: 2 days.\n"
        "Best regards, Apex Carrier Desk"
    ),
    "WhatsApp — Atlanta -> Chicago Dedicated Dry Van (Competitive)": (
        "Quick quote ATL to CHI — Dedicated 53' Dry Van, 24k lbs. "
        "Rate $1,140 total, 1 day transit. Ready to lock."
    ),
    "Email — Miami -> Seattle Reefer (Suspicious Low / Scope Check)": (
        "RE: MIA to SEA cold chain urgent\n"
        "Quote: $3,600 for Refrigerated load Miami -> Seattle, 41,000 lbs, "
        "transit 4 days (Spot). Please confirm tender."
    ),
}

SAMPLE_MULTI_BID_CSV = """carrier,origin,destination,load_type,booking_type,weight_lbs,quoted_rate,transit_days
BlueRidge Freight,Chicago,Los Angeles,Refrigerated,Spot,38500,6150,3
Heartland Carriers,Chicago,Los Angeles,Refrigerated,Spot,38500,5180,3
Pacific Linehaul,Chicago,Los Angeles,Refrigerated,Dedicated,38500,4920,3
Summit Express,Dallas,New York,Dry Van,Spot,29000,4350,2
Keystone Logistics,Dallas,New York,Dry Van,Contract,29000,3980,2
"""


@dataclass
class ParsedRFQ:
    """Structured fields extracted from an unstructured WhatsApp/email freight quote."""

    origin_city: str
    destination_city: str
    load_type: str = "Dry Van"
    booking_type: str = "Spot"
    weight_lbs: float = 28000.0
    quoted_rate: float = 0.0
    transit_days: int = 2
    rate_basis: str = "total"
    raw_text: str = ""
    parser_mode: str = "Demo Mode (Deterministic Regex)"


@dataclass
class QuoteDecision:
    """Complete ROI Decision Card output for an analyzed freight quote."""

    lane_found: bool
    parsed: ParsedRFQ
    lane_name: str = ""
    distance_miles: float = 0.0
    typical_transit_days: int = 0
    sql_median_revenue: float = 0.0
    sql_p25_revenue: float = 0.0
    sql_p75_revenue: float = 0.0
    sql_median_rpm: float = 0.0
    ml_predicted_revenue: float = 0.0
    ml_predicted_rpm: float = 0.0
    blended_fair_rate: float = 0.0
    quoted_rpm: float = 0.0
    variance_pct: float = 0.0
    estimated_savings_usd: float = 0.0
    verdict: str = "UNMATCHED"
    verdict_tone: str = "neutral"
    on_time_delivery_pct: float = 0.0
    avg_detention_min: float = 0.0
    on_time_risk_note: str = ""
    lane_avg_mpg: float = 0.0
    fuel_efficiency_note: str = ""
    spot_vs_dedicated_note: str = ""
    copilot_summary: str = ""
    shap_drivers: list[dict[str, Any]] = field(default_factory=list)
    tool_trace: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize decision card to a plain dictionary."""
        data = asdict(self)
        data["parsed"] = asdict(self.parsed)
        return data


def _find_cities_in_order(text: str) -> list[str]:
    """Find canonical hub cities in left-to-right order of appearance in text."""
    # Sort alias keys longest-first so 'los angeles' matches before 'la'
    sorted_aliases = sorted(CITY_ALIASES.keys(), key=len, reverse=True)
    pattern = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted_aliases) + r")\b", re.IGNORECASE)
    found: list[str] = []
    for match in pattern.finditer(text):
        canonical = CITY_ALIASES[match.group(1).lower()]
        if not found or found[-1] != canonical:
            if canonical not in found:
                found.append(canonical)
    return found


def parse_rfq_text_deterministic(text: str, db_path: Any = DEFAULT_DB_PATH) -> ParsedRFQ:
    """Parse unstructured WhatsApp/email RFQ text using deterministic regex & city resolution."""
    cleaned = text.strip()
    cities = _find_cities_in_order(cleaned)
    origin_city = cities[0] if len(cities) >= 1 else ""
    destination_city = cities[1] if len(cities) >= 2 else ""

    # Load type detection
    if re.search(r"\b(reefer|refrigerated|cold[\s-]?chain|frozen|chilled|temp[\s-]?controlled)\b", cleaned, re.I):
        load_type = "Refrigerated"
    else:
        load_type = "Dry Van"

    # Booking type detection
    if re.search(r"\bdedicated\b", cleaned, re.I):
        booking_type = "Dedicated"
    elif re.search(r"\bcontract\b", cleaned, re.I):
        booking_type = "Contract"
    else:
        booking_type = "Spot"

    # Weight extraction (lbs, k lbs, tons)
    weight_lbs = 28000.0
    m_k_lbs = re.search(r"(\d+(?:\.\d+)?)\s*k\s*(?:lbs?|pounds?)\b", cleaned, re.I)
    m_lbs = re.search(r"(\d{1,3}(?:,\d{3})+|\d{4,5})\s*(?:lbs?|pounds?)\b", cleaned, re.I)
    m_tons = re.search(r"(\d+(?:\.\d+)?)\s*tons?\b", cleaned, re.I)
    if m_k_lbs:
        weight_lbs = float(m_k_lbs.group(1)) * 1000.0
    elif m_lbs:
        weight_lbs = float(m_lbs.group(1).replace(",", ""))
    elif m_tons:
        weight_lbs = float(m_tons.group(1)) * 2000.0

    # Transit days extraction (days or hours)
    transit_days = 2
    m_days = re.search(r"(?:transit|eta|delivery)?[:\s]*(\d+)\s*(?:day|days|d)\b", cleaned, re.I)
    m_hrs = re.search(r"(\d+)\s*(?:hrs?|hours?)\b", cleaned, re.I)
    if m_days:
        transit_days = max(1, int(m_days.group(1)))
    elif m_hrs:
        transit_days = max(1, round(int(m_hrs.group(1)) / 24.0))

    # Quoted rate extraction ($X,XXX, USD XXXX, X.Xk, or $X.XX/mi)
    quoted_rate = 0.0
    rate_basis = "total"
    m_rpm = re.search(r"\$?\s*(\d+(?:\.\d+)?)\s*/\s*(?:mi|mile)\b", cleaned, re.I)
    m_k_rate = re.search(r"\$?\s*(\d+(?:\.\d+)?)\s*k\b(?!\s*(?:lbs?|pounds?))", cleaned, re.I)
    m_dollar = re.search(r"(?:quote|rate|price|all-in|linehaul|usd|\$)[^\d\n]{0,12}(\d{1,3}(?:,\d{3})+|\d{3,5}(?:\.\d{1,2})?)", cleaned, re.I)
    m_plain_dollar = re.search(r"\$\s*(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?)", cleaned)

    if m_rpm:
        quoted_rate = float(m_rpm.group(1))
        rate_basis = "per_mile"
    elif m_plain_dollar:
        quoted_rate = float(m_plain_dollar.group(1).replace(",", ""))
    elif m_k_rate:
        quoted_rate = float(m_k_rate.group(1)) * 1000.0
    elif m_dollar:
        quoted_rate = float(m_dollar.group(1).replace(",", ""))

    # Convert per-mile quote to total load quote if lane exists
    if rate_basis == "per_mile" and origin_city and destination_city:
        bench = lookup_lane_benchmark(origin_city, destination_city, db_path=db_path)
        if bench.get("found"):
            quoted_rate = round(quoted_rate * float(bench["typical_distance_miles"]), 2)
            rate_basis = "total (converted from $/mi)"

    return ParsedRFQ(
        origin_city=origin_city,
        destination_city=destination_city,
        load_type=load_type,
        booking_type=booking_type,
        weight_lbs=weight_lbs,
        quoted_rate=quoted_rate,
        transit_days=transit_days,
        rate_basis=rate_basis,
        raw_text=cleaned,
        parser_mode="Demo Mode (Deterministic Regex)",
    )


def evaluate_parsed_quote(
    parsed: ParsedRFQ,
    artifact: dict[str, Any] | None = None,
    db_path: Any = DEFAULT_DB_PATH,
    model_path: Any = DEFAULT_MODEL_PATH,
    tool_trace: list[str] | None = None,
    llm_summary: str | None = None,
) -> QuoteDecision:
    """Evaluate a parsed RFQ against DuckDB benchmarks and LightGBM fair-rate predictions."""
    trace = list(tool_trace or [])
    if not parsed.origin_city or not parsed.destination_city:
        return QuoteDecision(
            lane_found=False,
            parsed=parsed,
            copilot_summary=(
                "Could not identify both origin and destination cities from the quote. "
                "Please include two US freight hubs (e.g., Chicago to Los Angeles, Dallas -> New York)."
            ),
            tool_trace=trace,
        )

    bench = lookup_lane_benchmark(
        parsed.origin_city,
        parsed.destination_city,
        load_type=parsed.load_type,
        booking_type=parsed.booking_type,
        db_path=db_path,
    )
    trace.append(
        f"lookup_lane_benchmark(origin='{parsed.origin_city}', dest='{parsed.destination_city}', "
        f"load_type='{parsed.load_type}', booking_type='{parsed.booking_type}')"
    )

    if not bench.get("found"):
        lanes_df = list_lanes(db_path=db_path)
        sample_lanes = ", ".join(lanes_df["lane_name"].head(6).tolist())
        return QuoteDecision(
            lane_found=False,
            parsed=parsed,
            copilot_summary=(
                f"Lane '{parsed.origin_city} -> {parsed.destination_city}' was not found in the 58 modeled network lanes. "
                f"Example supported lanes: {sample_lanes}."
            ),
            tool_trace=trace,
        )

    loaded_artifact = artifact if artifact is not None else load_model_artifact(model_path=model_path)
    dist = float(bench["typical_distance_miles"])
    typical_days = int(bench["typical_transit_days"])

    ml_pred = predict_single_quote(
        loaded_artifact,
        origin_city=str(bench["origin_city"]),
        origin_state=str(bench["origin_state"]),
        destination_city=str(bench["destination_city"]),
        destination_state=str(bench["destination_state"]),
        typical_distance_miles=dist,
        typical_transit_days=typical_days,
        load_type=parsed.load_type,
        booking_type=parsed.booking_type,
        customer_type=parsed.booking_type,
        weight_lbs=parsed.weight_lbs,
    )
    trace.append(
        f"predict_fair_freight_cost(lane='{bench['lane_name']}', weight={int(parsed.weight_lbs)} lbs)"
    )

    sql_med = float(bench["median_revenue"])
    ml_fair = float(ml_pred.predicted_revenue)
    blended_fair = round(0.5 * sql_med + 0.5 * ml_fair, 2)

    quoted = float(parsed.quoted_rate) if parsed.quoted_rate > 0 else blended_fair
    quoted_rpm = round(quoted / max(dist, 1.0), 3)
    variance_pct = round(((quoted - blended_fair) / max(blended_fair, 1.0)) * 100.0, 2)
    est_savings = round(max(0.0, quoted - blended_fair), 2)

    if variance_pct > 15.0:
        verdict = "REJECT / RE-BID"
        tone = "high_risk"
    elif variance_pct > 5.0:
        verdict = "NEGOTIATE"
        tone = "caution"
    elif variance_pct >= -20.0:
        verdict = "ACCEPT (COMPETITIVE)"
        tone = "favorable"
    else:
        verdict = "VERIFY SCOPE (BELOW FLOOR)"
        tone = "caution"

    ontime_pct = float(bench["on_time_delivery_pct"])
    detention_min = float(bench["avg_delivery_detention_min"])
    if parsed.transit_days < typical_days:
        sla_flag = (
            f"Carrier promises {parsed.transit_days}d vs. {typical_days}d typical lane transit—verify team drivers. "
        )
    else:
        sla_flag = ""

    risk_tier = "High" if ontime_pct < 45.0 or detention_min > 110.0 else "Moderate"
    on_time_note = (
        f"{sla_flag}{risk_tier} SLA risk: {ontime_pct:.1f}% historical on-time delivery "
        f"with {detention_min:.0f} min avg delivery detention on this lane."
    )

    lane_mpg = float(bench["avg_mpg"])
    est_gallons = dist / max(lane_mpg, 1.0)
    fleet_mpg = 6.50
    mpg_delta = lane_mpg - fleet_mpg
    mpg_label = "above" if mpg_delta >= 0 else "below"
    fuel_note = (
        f"Lane fleet averages {lane_mpg:.2f} MPG ({abs(mpg_delta):.2f} MPG {mpg_label} network 6.50 MPG avg; "
        f"~{est_gallons:.0f} gal fuel burn for {int(dist):,} mi; avg historical FSC ${float(bench['avg_fuel_surcharge']):,.0f})."
    )

    # Spot vs Dedicated spread context
    breakdown = {row["booking_type"]: row for row in bench.get("booking_breakdown", [])}
    if "Spot" in breakdown and "Dedicated" in breakdown:
        spot_med = float(breakdown["Spot"]["median_revenue"])
        ded_med = float(breakdown["Dedicated"]["median_revenue"])
        spread = spot_med - ded_med
        spot_note = (
            f"Spot median ${spot_med:,.0f} vs. Dedicated median ${ded_med:,.0f} "
            f"(${abs(spread):,.0f} {'Spot premium' if spread > 0 else 'Dedicated delta'})."
        )
    else:
        spot_note = "Single booking tier available for this slice."

    default_summary = (
        f"Quote of ${quoted:,.0f} (${quoted_rpm:.2f}/mi) on {bench['lane_name']} ({int(dist):,} mi, {parsed.load_type}) "
        f"is {variance_pct:+.1f}% vs. the ${blended_fair:,.0f} blended fair target "
        f"(SQL lane median ${sql_med:,.0f} | LightGBM ${ml_fair:,.0f}). "
        + (
            f"Counter at ${blended_fair:,.0f} to capture ~${est_savings:,.0f} in savings."
            if est_savings > 50
            else "Rate sits within or below historical fair-market band."
        )
    )

    return QuoteDecision(
        lane_found=True,
        parsed=parsed,
        lane_name=str(bench["lane_name"]),
        distance_miles=dist,
        typical_transit_days=typical_days,
        sql_median_revenue=round(sql_med, 2),
        sql_p25_revenue=round(float(bench["p25_revenue"]), 2),
        sql_p75_revenue=round(float(bench["p75_revenue"]), 2),
        sql_median_rpm=round(float(bench["median_rate_per_mile"]), 3),
        ml_predicted_revenue=round(ml_fair, 2),
        ml_predicted_rpm=round(float(ml_pred.predicted_rate_per_mile), 3),
        blended_fair_rate=blended_fair,
        quoted_rpm=quoted_rpm,
        variance_pct=variance_pct,
        estimated_savings_usd=est_savings,
        verdict=verdict,
        verdict_tone=tone,
        on_time_delivery_pct=ontime_pct,
        avg_detention_min=detention_min,
        on_time_risk_note=on_time_note,
        lane_avg_mpg=lane_mpg,
        fuel_efficiency_note=fuel_note,
        spot_vs_dedicated_note=spot_note,
        copilot_summary=llm_summary or default_summary,
        shap_drivers=ml_pred.shap_contributions[:6],
        tool_trace=trace,
    )


def analyze_rfq_quote(
    quote_text: str,
    api_key: str | None = None,
    artifact: dict[str, Any] | None = None,
    db_path: Any = DEFAULT_DB_PATH,
    model_path: Any = DEFAULT_MODEL_PATH,
) -> QuoteDecision:
    """Analyze an unstructured freight quote using Gemini tool-calling when keyed, else Demo Mode."""
    cleaned_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    loaded_artifact = artifact if artifact is not None else load_model_artifact(model_path=model_path)

    if not cleaned_key:
        parsed = parse_rfq_text_deterministic(quote_text, db_path=db_path)
        return evaluate_parsed_quote(parsed, artifact=loaded_artifact, db_path=db_path, model_path=model_path)

    tool_trace: list[str] = []

    def tool_lookup_lane_benchmark(
        origin_city: str,
        destination_city: str,
        load_type: str = "Dry Van",
        booking_type: str = "Spot",
    ) -> dict[str, Any]:
        """Look up historical DuckDB freight rate benchmarks, transit hours, and booking spreads for an OD lane."""
        tool_trace.append(
            f"Gemini -> tool_lookup_lane_benchmark('{origin_city}', '{destination_city}', '{load_type}', '{booking_type}')"
        )
        return lookup_lane_benchmark(
            origin_city=origin_city,
            destination_city=destination_city,
            load_type=load_type,
            booking_type=booking_type,
            db_path=db_path,
        )

    def tool_predict_fair_freight_cost(
        origin_city: str,
        destination_city: str,
        load_type: str = "Dry Van",
        booking_type: str = "Spot",
        weight_lbs: float = 28000.0,
    ) -> dict[str, Any]:
        """Predict leak-free fair linehaul freight revenue and rate-per-mile using the LightGBM model."""
        tool_trace.append(
            f"Gemini -> tool_predict_fair_freight_cost('{origin_city}', '{destination_city}', '{load_type}', {weight_lbs})"
        )
        bench = lookup_lane_benchmark(origin_city, destination_city, db_path=db_path)
        if not bench.get("found"):
            return {"found": False}
        pred = predict_single_quote(
            loaded_artifact,
            origin_city=str(bench["origin_city"]),
            origin_state=str(bench["origin_state"]),
            destination_city=str(bench["destination_city"]),
            destination_state=str(bench["destination_state"]),
            typical_distance_miles=float(bench["typical_distance_miles"]),
            typical_transit_days=int(bench["typical_transit_days"]),
            load_type=load_type,
            booking_type=booking_type,
            customer_type=booking_type,
            weight_lbs=float(weight_lbs),
        )
        return {
            "found": True,
            "predicted_revenue": pred.predicted_revenue,
            "predicted_rate_per_mile": pred.predicted_rate_per_mile,
            "top_drivers": pred.shap_contributions[:4],
        }

    def tool_get_lane_efficiency_risk(origin_city: str, destination_city: str) -> dict[str, Any]:
        """Fetch historical on-time delivery %, detention minutes, and fleet MPG efficiency for a lane."""
        tool_trace.append(f"Gemini -> tool_get_lane_efficiency_risk('{origin_city}', '{destination_city}')")
        bench = lookup_lane_benchmark(origin_city, destination_city, db_path=db_path)
        if not bench.get("found"):
            return {"found": False}
        return {
            "found": True,
            "on_time_delivery_pct": bench["on_time_delivery_pct"],
            "avg_delivery_detention_min": bench["avg_delivery_detention_min"],
            "avg_mpg": bench["avg_mpg"],
            "typical_transit_days": bench["typical_transit_days"],
        }

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=cleaned_key)
        prompt = (
            "You are ShipSense, a freight procurement analyst. Parse the carrier RFQ quote below, "
            "call the benchmark, fair-cost predictor, and efficiency-risk tools, and respond ONLY with a JSON object "
            "containing keys: origin_city, destination_city, load_type ('Dry Van' or 'Refrigerated'), "
            "booking_type ('Spot', 'Dedicated', or 'Contract'), weight_lbs (number), quoted_rate (total USD number), "
            "transit_days (integer), and executive_recommendation (2 concise sentences).\n\n"
            f"RFQ TEXT:\n{quote_text}"
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                tools=[
                    tool_lookup_lane_benchmark,
                    tool_predict_fair_freight_cost,
                    tool_get_lane_efficiency_risk,
                ],
                temperature=0.1,
            ),
        )
        raw_resp = (response.text or "").strip()
        json_match = re.search(r"\{.*\}", raw_resp, re.DOTALL)
        if not json_match:
            raise ValueError("Gemini response did not return JSON payload.")
        payload = json.loads(json_match.group(0))

        parsed = ParsedRFQ(
            origin_city=str(payload.get("origin_city", "")),
            destination_city=str(payload.get("destination_city", "")),
            load_type=str(payload.get("load_type", "Dry Van")),
            booking_type=str(payload.get("booking_type", "Spot")),
            weight_lbs=float(payload.get("weight_lbs", 28000.0)),
            quoted_rate=float(payload.get("quoted_rate", 0.0)),
            transit_days=int(payload.get("transit_days", 2)),
            rate_basis="total",
            raw_text=quote_text,
            parser_mode="Gemini 2.5 Flash (Live Tool-Calling)",
        )
        return evaluate_parsed_quote(
            parsed,
            artifact=loaded_artifact,
            db_path=db_path,
            model_path=model_path,
            tool_trace=tool_trace,
            llm_summary=str(payload.get("executive_recommendation", "")).strip() or None,
        )
    except Exception as exc:
        parsed = parse_rfq_text_deterministic(quote_text, db_path=db_path)
        parsed.parser_mode = f"Demo Mode Fallback (Gemini unavailable: {type(exc).__name__})"
        return evaluate_parsed_quote(
            parsed,
            artifact=loaded_artifact,
            db_path=db_path,
            model_path=model_path,
            tool_trace=tool_trace,
        )


def analyze_multi_bid_csv(
    bids_df: pd.DataFrame,
    artifact: dict[str, Any] | None = None,
    db_path: Any = DEFAULT_DB_PATH,
    model_path: Any = DEFAULT_MODEL_PATH,
) -> pd.DataFrame:
    """Evaluate a multi-bid carrier CSV DataFrame and rank bids against ShipSense benchmarks."""
    loaded_artifact = artifact if artifact is not None else load_model_artifact(model_path=model_path)
    required = {"origin", "destination", "quoted_rate"}
    lower_cols = {c.lower().strip(): c for c in bids_df.columns}
    if not required.issubset(lower_cols):
        missing = sorted(required - set(lower_cols))
        raise ValueError(f"CSV is missing required columns: {missing}")

    rows: list[dict[str, Any]] = []
    for idx, rec in bids_df.iterrows():
        carrier = str(rec[lower_cols["carrier"]]) if "carrier" in lower_cols else f"Carrier {idx + 1}"
        origin_raw = str(rec[lower_cols["origin"]])
        dest_raw = str(rec[lower_cols["destination"]])
        origin_city = _find_cities_in_order(origin_raw)[0] if _find_cities_in_order(origin_raw) else origin_raw.strip()
        dest_city = _find_cities_in_order(dest_raw)[0] if _find_cities_in_order(dest_raw) else dest_raw.strip()

        load_type = str(rec[lower_cols["load_type"]]) if "load_type" in lower_cols else "Dry Van"
        booking_type = str(rec[lower_cols["booking_type"]]) if "booking_type" in lower_cols else "Spot"
        weight_lbs = float(rec[lower_cols["weight_lbs"]]) if "weight_lbs" in lower_cols else 28000.0
        quoted_rate = float(rec[lower_cols["quoted_rate"]])
        transit_days = int(rec[lower_cols["transit_days"]]) if "transit_days" in lower_cols else 2

        parsed = ParsedRFQ(
            origin_city=origin_city,
            destination_city=dest_city,
            load_type="Refrigerated" if "refrig" in load_type.lower() or "reefer" in load_type.lower() else "Dry Van",
            booking_type=booking_type if booking_type in {"Spot", "Dedicated", "Contract"} else "Spot",
            weight_lbs=weight_lbs,
            quoted_rate=quoted_rate,
            transit_days=transit_days,
            parser_mode="Batch CSV Evaluator",
        )
        decision = evaluate_parsed_quote(
            parsed,
            artifact=loaded_artifact,
            db_path=db_path,
            model_path=model_path,
        )
        rows.append(
            {
                "Carrier": carrier,
                "Lane": decision.lane_name or f"{origin_city} -> {dest_city}",
                "Equipment": parsed.load_type,
                "Booking": parsed.booking_type,
                "Quoted ($)": round(quoted_rate, 2),
                "Fair Target ($)": decision.blended_fair_rate,
                "Variance (%)": decision.variance_pct,
                "Est. Savings ($)": decision.estimated_savings_usd,
                "On-Time (%)": decision.on_time_delivery_pct,
                "Lane MPG": decision.lane_avg_mpg,
                "Verdict": decision.verdict,
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["Variance (%)", "Quoted ($)"]).reset_index(drop=True)
    return out
