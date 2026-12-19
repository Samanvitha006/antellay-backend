import io
import os
import re
import hmac
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from telemanom_engine import (
    ALLOWED_DETECTORS,
    BENCHMARK_CHANNELS,
    DATA_DIR,
    compute_signal_integrity,
    evaluate_predictions,
    generate_simulated_health_telemetry,
    inject_degraded_condition,
    load_channel_data,
    run_detectors,
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB streaming cap
CHUNK_SIZE = 64 * 1024
ALLOWED_CONDITIONS = {"nominal", "blackout_15", "rf_noise", "frozen_sensor"}

app = FastAPI(title="AEGIS Antellay Telemetry API", version="2.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def verify_api_key(x_api_key: Optional[str] = Header(default=None, alias="X-API-Key")) -> None:
    expected = os.getenv("AEGIS_API_KEY", "").strip()
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key.strip(), expected):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


def _validate_condition(condition: str) -> str:
    cond = (condition or "nominal").strip().lower()
    if cond not in ALLOWED_CONDITIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid condition '{condition}'. Allowed: {sorted(ALLOWED_CONDITIONS)}",
        )
    return cond


def _validate_channel_safe(channel: str) -> str:
    clean = (channel or "").strip()
    if not re.match(r"^[A-Za-z0-9_-]{1,32}$", clean) or clean not in BENCHMARK_CHANNELS:
        raise HTTPException(status_code=400, detail="Invalid or unsupported channel ID")
    resolved_dir = os.path.realpath(DATA_DIR)
    candidate = os.path.realpath(os.path.join(resolved_dir, f"{clean}_test.parquet"))
    if os.path.commonpath([resolved_dir, candidate]) != resolved_dir:
        raise HTTPException(status_code=400, detail="Channel path escapes data directory")
    return clean


def _validate_detector_safe(detector_type: str) -> str:
    if detector_type not in ALLOWED_DETECTORS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported detector_type '{detector_type}'. Allowed: {sorted(ALLOWED_DETECTORS)}",
        )
    return detector_type


async def _read_upload_with_limit(file: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    filename = (file.filename or "").lower()
    if not (filename.endswith(".csv") or filename.endswith(".parquet")):
        raise HTTPException(status_code=400, detail="Only .csv and .parquet files are supported")

    chunks = []
    total = 0
    while True:
        chunk = await file.read(CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 10 MB limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _apply_causal_imputation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr = train_df.copy().reset_index(drop=True)
    te = test_df.copy().reset_index(drop=True)
    for col in feature_cols:
        if col not in tr.columns:
            tr[col] = 0.0
        if col not in te.columns:
            te[col] = np.nan
        tr_series = pd.to_numeric(tr[col], errors="coerce")
        median_val = float(tr_series.median()) if not tr_series.dropna().empty else 0.0
        tr[col] = tr_series.ffill().bfill().fillna(median_val)
        te_series = pd.to_numeric(te[col], errors="coerce")
        te[col] = te_series.ffill().fillna(median_val)
    return tr, te


def _split_chronological(df: pd.DataFrame, train_ratio: float = 0.6) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    clean = df.copy().reset_index(drop=True)
    if "timestep" not in clean.columns:
        clean["timestep"] = np.arange(len(clean))
    numeric_cols = [
        c for c in clean.select_dtypes(include=[np.number]).columns
        if c not in {"timestep", "ground_truth"}
    ]
    if "value" not in clean.columns:
        if not numeric_cols:
            raise HTTPException(status_code=400, detail="Telemetry file has no numeric value column")
        clean["value"] = clean[numeric_cols[0]].astype(float)
    feature_cols = ["value"] + [c for c in numeric_cols if c != "value"]
    split_idx = max(10, min(len(clean) - 5, int(len(clean) * train_ratio)))
    return clean.iloc[:split_idx].copy(), clean.iloc[split_idx:].copy(), feature_cols


def _build_predictive_health(test_df: pd.DataFrame, preds_df: pd.DataFrame) -> dict:
    if "battery_pct" not in test_df.columns or len(test_df) < 10:
        return {
            "available": False,
            "battery_level": "N/A",
            "time_to_critical": "N/A",
            "risk_level": "N/A",
            "limitation": "No battery_pct column in this telemetry source; SoC trend unavailable.",
        }
    series = pd.to_numeric(test_df["battery_pct"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(series) < 10:
        return {
            "available": False,
            "battery_level": "N/A",
            "time_to_critical": "N/A",
            "risk_level": "N/A",
            "limitation": "Insufficient valid battery_pct samples for OLS trend.",
        }
    tail = series[-20:]
    slope = float(np.polyfit(np.arange(len(tail)), tail, 1)[0])
    current_val = float(tail[-1])
    anom_rate = float(preds_df["Predicted_Anomaly"].mean()) if "Predicted_Anomaly" in preds_df.columns else 0.0

    if slope < -0.5 and current_val < 50.0:
        ttc = f"~{max(1, int((current_val - 20.0) / abs(slope)))} steps"
        risk = "HIGH RISK"
    elif slope < -0.15 or anom_rate > 0.15:
        ttc = "~25-50 steps (est.)"
        risk = "MODERATE"
    else:
        ttc = "Nominal / >100 steps"
        risk = "LOW"

    return {
        "available": True,
        "battery_level": f"{current_val:.1f}%",
        "time_to_critical": ttc,
        "risk_level": risk,
        "limitation": f"OLS linear trend over {len(tail)} samples; prototype indicator only.",
    }
def _build_triage_and_rca(preds_df: pd.DataFrame, multi_channel: dict) -> tuple[list[dict], dict]:
    flagged = preds_df[preds_df["Predicted_Anomaly"] == 1]
    triage_log = []
    for _, row in flagged.tail(25).iterrows():
        triage_log.append({
            "timestep": int(row["timestep"]),
            "value": round(float(row["value"]), 4),
            "baseline_value": round(float(row.get("baseline_value", row["value"])), 4),
            "Anomaly_Score": round(float(row.get("Anomaly_Score", 0.0)), 3),
            "Severity": str(row.get("Severity", "Medium")),
            "Anomaly_Pattern": str(row.get("Anomaly_Pattern", "Deviation")),
            "Pattern_Evidence": str(row.get("Pattern_Evidence", "")),
            "Supporting_Evidence": str(row.get("Supporting_Evidence", "")),
        })

    contributors = multi_channel.get("top_contributors") or []
    top_col = (contributors[0]["channel"] if contributors else "value").lower()
    primary = "General Spacecraft Bus"
    if any(k in top_col for k in ("battery", "soc", "volt", "power", "bus")):
        primary = "Power / Battery Subsystem"
    elif any(k in top_col for k in ("temp", "thermal")):
        primary = "Thermal Control Subsystem"

    root_cause = {
        "primary_suspect": primary,
        "disclaimer": "Statistical/keyword hypothesis only — human engineering review required.",
        "ranked_hypotheses": [
            {
                "subsystem": primary,
                "uncertainty": f"Based on {len(flagged)} flagged test points and top |Z| contributor ({top_col}).",
            }
        ],
    }
    return triage_log, root_cause

def _compute_stress_overlap(preds_df: pd.DataFrame, signal_integrity: dict) -> dict:
    if "timestep" not in preds_df.columns or "Predicted_Anomaly" not in preds_df.columns:
        return {
            "condition": signal_integrity.get("condition_applied", "nominal"),
            "flagged_in_imputed": 0,
            "flagged_in_flatline": 0,
            "noise_floor_ratio": signal_integrity.get("noise_floor_ratio", 1.0),
        }

    flagged_steps = set(
        preds_df.loc[preds_df["Predicted_Anomaly"] == 1, "timestep"].astype(int).tolist()
    )
    imputed_steps = set(int(t) for t in (signal_integrity.get("imputed_timesteps") or []))
    flatline_steps = set(int(t) for t in (signal_integrity.get("flatline_timesteps") or []))

    return {
        "condition": signal_integrity.get("condition_applied", "nominal"),
        "flagged_in_imputed": len(flagged_steps & imputed_steps),
        "flagged_in_flatline": len(flagged_steps & flatline_steps),
        "noise_floor_ratio": signal_integrity.get("noise_floor_ratio", 1.0),
    }
def _format_response(
    source_label: str,
    source_type: str,
    disclosure: str,
    is_simulated: bool,
    train_df: pd.DataFrame,
    test_df_raw: pd.DataFrame,
    feature_cols: list[str],
    anomaly_sequences: list,
    detector_type: str,
    threshold_pct: float,
    condition: str,
) -> dict:
    signal_integrity = compute_signal_integrity(
        raw_test_df=test_df_raw,
        train_df=train_df,
        value_col="value",
        condition=condition,
    )
    train_imp, test_imp = _apply_causal_imputation(train_df, test_df_raw, feature_cols)

    preds_df = run_detectors(
        train_df=train_imp,
        test_df=test_imp,
        feature_cols=feature_cols,
        detector_type=detector_type,
        threshold_pct=threshold_pct,
    )
    stress_summary = _compute_stress_overlap(preds_df, signal_integrity)
    metrics = evaluate_predictions(preds_df, anomaly_sequences)
    multi_channel = preds_df.attrs.get("multi_channel_summary", {})
    triage_log, root_cause = _build_triage_and_rca(preds_df, multi_channel)
    predictive_health = _build_predictive_health(test_imp, preds_df)

    window_df = preds_df.tail(200).copy()
    predictions = [
        {
            "timestep": int(row["timestep"]),
            "value": float(row["value"]),
            "baseline_value": float(row.get("baseline_value", row["value"])),
            "Anomaly_Score": float(row.get("Anomaly_Score", 0.0)),
            "Predicted_Anomaly": int(row.get("Predicted_Anomaly", 0)),
            "Severity": str(row.get("Severity", "Nominal")),
        }
        for _, row in window_df.iterrows()
    ]

    return {
        "data_source": {
            "label": source_label,
            "type": source_type,
            "disclosure": disclosure,
            "is_live": False,
            "is_simulated": is_simulated,
        },
        "metrics": metrics,
        "predictions": predictions,
        "triage_log": triage_log,
        "root_cause": root_cause,
        "multi_channel": multi_channel,
        "predictive_health": predictive_health,
        "signal_integrity": signal_integrity,
        "stress_summary": stress_summary,
    }


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "version": "2.3.0"}


@app.get("/run-inference", dependencies=[Depends(verify_api_key)])
def run_inference(
    channel: str = Query("P-1"),
    detector_type: str = Query("Isolation Forest (Unsupervised ML)"),
    threshold_pct: float = Query(1.0, ge=0.1, le=25.0),
    condition: str = Query("nominal"),
) -> dict:
    validated_channel = _validate_channel_safe(channel)
    validated_detector = _validate_detector_safe(detector_type)
    validated_condition = _validate_condition(condition)

    bundle = load_channel_data(validated_channel)
    is_synthetic = bool(bundle.get("is_synthetic", False))
    test_df_raw = inject_degraded_condition(
        bundle["test_df"], condition=validated_condition, value_col="value"
    )

    meta = BENCHMARK_CHANNELS.get(validated_channel, {})
    desc = meta.get("description", validated_channel)
    label = (
        f"Synthetic Demo Data · Offline Fallback ({validated_channel})"
        if is_synthetic
        else f"NASA Benchmark · {validated_channel} ({desc})"
    )
    disclosure = (
        "Offline synthetic fallback telemetry with an injected anomaly. Not live spacecraft data."
        if is_synthetic
        else "Official NASA Telemanom benchmark channel evaluated with causal test imputation."
    )

    return _format_response(
        source_label=label,
        source_type="synthetic_demo" if is_synthetic else "nasa_benchmark",
        disclosure=disclosure,
        is_simulated=is_synthetic,
        train_df=bundle["train_df"],
        test_df_raw=test_df_raw,
        feature_cols=bundle.get("feature_cols", ["value"]),
        anomaly_sequences=bundle.get("anomaly_sequences", []),
        detector_type=validated_detector,
        threshold_pct=threshold_pct,
        condition=validated_condition,
    )


@app.get("/simulated-health-demo", dependencies=[Depends(verify_api_key)])
def simulated_health_demo(
    detector_type: str = Query("Rolling Robust Baseline"),
    threshold_pct: float = Query(1.0, ge=0.1, le=25.0),
    condition: str = Query("nominal"),
) -> dict:
    validated_detector = _validate_detector_safe(detector_type)
    validated_condition = _validate_condition(condition)

    df = generate_simulated_health_telemetry(n_rows=120)
    train_df, test_df, feature_cols = _split_chronological(df, train_ratio=0.6)
    test_df_raw = inject_degraded_condition(test_df, condition=validated_condition, value_col="value")
    seqs = [[int(len(df) * 0.82) - len(train_df), len(test_df) - 1]]

    return _format_response(
        source_label="Simulated Power / Thermal Bus Demo",
        source_type="simulated_demo",
        disclosure="Clearly labelled simulated spacecraft power/thermal telemetry. Not live downlink.",
        is_simulated=True,
        train_df=train_df,
        test_df_raw=test_df_raw,
        feature_cols=feature_cols,
        anomaly_sequences=seqs,
        detector_type=validated_detector,
        threshold_pct=threshold_pct,
        condition=validated_condition,
    )


@app.post("/upload-telemetry", dependencies=[Depends(verify_api_key)])
async def upload_telemetry(
    file: UploadFile = File(...),
    detector_type: str = Query("Rolling Robust Baseline"),
    threshold_pct: float = Query(1.0, ge=0.1, le=25.0),
    condition: str = Query("nominal"),
) -> dict:
    validated_detector = _validate_detector_safe(detector_type)
    validated_condition = _validate_condition(condition)
    raw_bytes = await _read_upload_with_limit(file)

    try:
        filename = (file.filename or "").lower()
        df = (
            pd.read_parquet(io.BytesIO(raw_bytes))
            if filename.endswith(".parquet")
            else pd.read_csv(io.BytesIO(raw_bytes))
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse telemetry file: {exc}") from exc

    if len(df) < 20:
        raise HTTPException(status_code=400, detail="Telemetry file must contain at least 20 rows")

    train_df, test_df, feature_cols = _split_chronological(df, train_ratio=0.6)
    test_df_raw = inject_degraded_condition(test_df, condition=validated_condition, value_col="value")

    return _format_response(
        source_label=f"Uploaded Telemetry ({file.filename})",
        source_type="customer_upload",
        disclosure="User-uploaded telemetry file with causal train/test split and signal integrity audit.",
        is_simulated=False,
        train_df=train_df,
        test_df_raw=test_df_raw,
        feature_cols=feature_cols,
        anomaly_sequences=[],
        detector_type=validated_detector,
        threshold_pct=threshold_pct,
        condition=validated_condition,
    )
