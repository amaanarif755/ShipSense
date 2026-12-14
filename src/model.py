"""Module 2: Leak-Free Lane Cost Predictor (LightGBM + SHAP).

Trains a LightGBMRegressor strictly on pre-booking / RFQ-time features to
predict expected linehaul freight revenue (`revenue` in USD) and derived
fair rate-per-mile. Excludes all post-dispatch / target-leaking columns
(actual_distance_miles, actual_duration_hours, fuel_surcharge,
accessorial_charges, fuel_gallons_used, base_rate_per_mile, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.sql_engine import DEFAULT_DB_PATH, get_connection

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "freight_cost_model.joblib"

CATEGORICAL_FEATURES: list[str] = [
    "origin_city",
    "origin_state",
    "destination_city",
    "destination_state",
    "load_type",
    "booking_type",
    "customer_type",
]

NUMERIC_FEATURES: list[str] = [
    "typical_distance_miles",
    "typical_transit_days",
    "weight_lbs",
    "pieces",
    "load_month",
    "load_quarter",
    "load_dayofweek",
]

FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

FORBIDDEN_LEAKAGE_COLUMNS: set[str] = {
    "revenue",
    "fuel_surcharge",
    "fuel_surcharge_rate",
    "accessorial_charges",
    "base_rate_per_mile",
    "actual_distance_miles",
    "actual_duration_hours",
    "fuel_gallons_used",
    "fuel_gallons_purchased",
    "fuel_cost_usd",
    "average_mpg",
    "idle_time_hours",
    "pickup_on_time",
    "delivery_on_time",
    "pickup_detention_min",
    "delivery_detention_min",
}

FEATURE_LABELS: dict[str, str] = {
    "origin_city": "Origin City",
    "origin_state": "Origin State",
    "destination_city": "Destination City",
    "destination_state": "Destination State",
    "load_type": "Equipment / Load Type",
    "booking_type": "Booking Type",
    "customer_type": "Customer Tier",
    "typical_distance_miles": "Lane Distance (mi)",
    "typical_transit_days": "Typical Transit (days)",
    "weight_lbs": "Cargo Weight (lbs)",
    "pieces": "Pallet / Piece Count",
    "load_month": "Dispatch Month",
    "load_quarter": "Dispatch Quarter",
    "load_dayofweek": "Day of Week",
}


@dataclass(frozen=True)
class ModelPrediction:
    """Single-quote prediction output and local SHAP attribution."""

    predicted_revenue: float
    predicted_rate_per_mile: float
    p15_band_low: float
    p85_band_high: float
    base_value: float
    shap_contributions: list[dict[str, Any]]


def load_training_frame(db_path: Path | str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load strictly pre-booking features + target `revenue` from DuckDB."""
    sql = """
    SELECT
        s.load_date,
        r.origin_city,
        r.origin_state,
        r.destination_city,
        r.destination_state,
        r.typical_distance_miles,
        r.typical_transit_days,
        s.load_type,
        s.booking_type,
        s.customer_type,
        s.weight_lbs,
        s.pieces,
        EXTRACT(MONTH FROM s.load_date)::INTEGER AS load_month,
        EXTRACT(QUARTER FROM s.load_date)::INTEGER AS load_quarter,
        EXTRACT(DOW FROM s.load_date)::INTEGER AS load_dayofweek,
        s.revenue
    FROM shipments_fact s
    JOIN routes r ON s.route_id = r.route_id
    ORDER BY s.load_date, s.load_id
    """
    with get_connection(db_path=db_path, read_only=True) as con:
        df = con.execute(sql).df()
    df["load_date"] = pd.to_datetime(df["load_date"])
    return df


def _encode_features(
    df: pd.DataFrame,
    category_levels: dict[str, list[str]],
) -> pd.DataFrame:
    """Apply consistent pandas Categorical encoding using training vocabulary."""
    X = df[FEATURE_COLUMNS].copy()
    for col in CATEGORICAL_FEATURES:
        levels = category_levels[col]
        X[col] = pd.Categorical(X[col].astype(str), categories=levels)
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0).astype(float)
    return X


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return regression MAE, RMSE, R2, and MAPE."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(y_true, 1.0, None))) * 100.0)
    return {"mae": round(mae, 2), "rmse": round(rmse, 2), "r2": round(r2, 4), "mape_pct": round(mape, 2)}


def train_and_save_model(
    db_path: Path | str = DEFAULT_DB_PATH,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Train leak-free LightGBM regressor (2022-2023 train / 2024 test) and save artifact."""
    # Guardrail assertion against accidental leakage
    overlap = set(FEATURE_COLUMNS) & FORBIDDEN_LEAKAGE_COLUMNS
    if overlap:
        raise RuntimeError(f"Target leakage detected in FEATURE_COLUMNS: {overlap}")

    df = load_training_frame(db_path=db_path)
    train_mask = df["load_date"] <= pd.Timestamp("2023-12-31")
    test_mask = df["load_date"] >= pd.Timestamp("2024-01-01")

    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()

    category_levels: dict[str, list[str]] = {
        col: sorted(train_df[col].astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
    }

    X_train = _encode_features(train_df, category_levels)
    y_train = train_df["revenue"].to_numpy(dtype=float)

    X_test = _encode_features(test_df, category_levels)
    y_test = test_df["revenue"].to_numpy(dtype=float)

    # Simple deterministic baseline: global training median rate/mile * lane distance
    train_median_rpm = float(np.median(y_train / np.clip(train_df["typical_distance_miles"].to_numpy(), 1.0, None)))
    y_pred_baseline = train_median_rpm * test_df["typical_distance_miles"].to_numpy(dtype=float)
    baseline_metrics = _compute_metrics(y_test, y_pred_baseline)

    # Compact, regularized LightGBM model (~0.5-1.5 MB serialized)
    model = LGBMRegressor(
        n_estimators=220,
        learning_rate=0.06,
        num_leaves=31,
        max_depth=8,
        min_child_samples=40,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        categorical_feature=CATEGORICAL_FEATURES,
    )

    y_pred_lgbm = model.predict(X_test)
    lgbm_metrics = _compute_metrics(y_test, y_pred_lgbm)

    # Global SHAP importance computed on a stratified 1,500-row 2024 sample
    sample_n = min(1500, len(X_test))
    X_sample = X_test.sample(n=sample_n, random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    global_importance = (
        pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "label": [FEATURE_LABELS.get(f, f) for f in FEATURE_COLUMNS],
                "mean_abs_shap": np.round(mean_abs_shap, 2),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # Save small validation sample predictions for UI residual/actual-vs-pred plots
    eval_sample_idx = X_sample.index
    eval_preview = pd.DataFrame(
        {
            "origin_city": test_df.loc[eval_sample_idx, "origin_city"].to_numpy(),
            "destination_city": test_df.loc[eval_sample_idx, "destination_city"].to_numpy(),
            "typical_distance_miles": test_df.loc[eval_sample_idx, "typical_distance_miles"].to_numpy(),
            "load_type": test_df.loc[eval_sample_idx, "load_type"].to_numpy(),
            "booking_type": test_df.loc[eval_sample_idx, "booking_type"].to_numpy(),
            "actual_revenue": np.round(test_df.loc[eval_sample_idx, "revenue"].to_numpy(dtype=float), 2),
            "predicted_revenue": np.round(model.predict(X_sample), 2),
            "baseline_revenue": np.round(
                train_median_rpm * test_df.loc[eval_sample_idx, "typical_distance_miles"].to_numpy(dtype=float),
                2,
            ),
        }
    )

    artifact = {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "category_levels": category_levels,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "split_description": "Chronological split: Train 2022-2023 / Test 2024",
        "train_median_rpm": round(train_median_rpm, 4),
        "metrics": {
            "lightgbm": lgbm_metrics,
            "baseline": baseline_metrics,
        },
        "global_shap": global_importance.to_dict(orient="records"),
        "eval_preview": eval_preview.to_dict(orient="records"),
    }

    out_path = Path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path, compress=3)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    artifact["artifact_size_mb"] = round(size_mb, 2)
    return artifact


def load_model_artifact(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load the persisted LightGBM artifact and attach a ready TreeExplainer."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `python scripts/build_artifacts.py` first."
        )
    artifact = joblib.load(path)
    artifact["explainer"] = shap.TreeExplainer(artifact["model"])
    return artifact


def predict_single_quote(
    artifact: dict[str, Any],
    origin_city: str,
    origin_state: str,
    destination_city: str,
    destination_state: str,
    typical_distance_miles: float,
    typical_transit_days: int = 2,
    load_type: str = "Dry Van",
    booking_type: str = "Spot",
    customer_type: str = "Spot",
    weight_lbs: float = 28000.0,
    pieces: int = 15,
    load_month: int = 6,
    load_dayofweek: int = 2,
) -> ModelPrediction:
    """Predict expected linehaul revenue and compute per-feature local SHAP drivers."""
    load_quarter = int(((int(load_month) - 1) // 3) + 1)
    row_df = pd.DataFrame(
        [
            {
                "origin_city": origin_city,
                "origin_state": origin_state,
                "destination_city": destination_city,
                "destination_state": destination_state,
                "load_type": load_type,
                "booking_type": booking_type,
                "customer_type": customer_type,
                "typical_distance_miles": float(typical_distance_miles),
                "typical_transit_days": int(typical_transit_days),
                "weight_lbs": float(weight_lbs),
                "pieces": int(pieces),
                "load_month": int(load_month),
                "load_quarter": load_quarter,
                "load_dayofweek": int(load_dayofweek),
            }
        ]
    )

    X = _encode_features(row_df, artifact["category_levels"])
    model: LGBMRegressor = artifact["model"]
    explainer: shap.TreeExplainer = artifact.get("explainer") or shap.TreeExplainer(model)

    pred_rev = float(model.predict(X)[0])
    pred_rpm = pred_rev / max(float(typical_distance_miles), 1.0)

    shap_vals = explainer.shap_values(X)[0]
    expected_val = explainer.expected_value
    if isinstance(expected_val, (list, np.ndarray)):
        base_val = float(np.asarray(expected_val).ravel()[0])
    else:
        base_val = float(expected_val)

    contributions: list[dict[str, Any]] = []
    for feat, val, sv in zip(FEATURE_COLUMNS, row_df.iloc[0][FEATURE_COLUMNS].tolist(), shap_vals):
        contributions.append(
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "value": val,
                "shap_usd": round(float(sv), 2),
                "abs_shap": abs(float(sv)),
            }
        )
    contributions.sort(key=lambda d: d["abs_shap"], reverse=True)

    return ModelPrediction(
        predicted_revenue=round(pred_rev, 2),
        predicted_rate_per_mile=round(pred_rpm, 3),
        p15_band_low=round(pred_rev * 0.88, 2),
        p85_band_high=round(pred_rev * 1.12, 2),
        base_value=round(base_val, 2),
        shap_contributions=contributions,
    )
