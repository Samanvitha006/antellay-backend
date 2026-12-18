import os
import re
import hmac
from typing import Optional

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from telemanom_engine import (
    BENCHMARK_CHANNELS,
    DATA_DIR,
    ALLOWED_DETECTORS,
    build_predictive_health,
    compute_signal_integrity,
    extract_triage_and_rca,
    fit_and_apply_train_imputation,
    inject_degraded_condition,
    load_benchmark_channel,
    run_detectors,
    validate_channel_id,
    validate_detector_type,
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
    if not re.match(r"^[A-Za-z0-9_-]{1,32}$", channel or ""):
        raise HTTPException(status_code=400, detail="Invalid channel ID format")
    try:
        validated = validate_channel_id(channel)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    resolved_dir = os.path.realpath(DATA_DIR)
    candidate = os.path.realpath(os.path.join(resolved_dir, f"{validated}.csv"))
    if os.path.commonpath([resolved_dir, candidate]) != resolved_dir:
        raise HTTPException(status_code=400, detail="Channel path escapes data directory")
    return validated


def _validate_detector_safe(detector_type: str) -> str:
    try:
        return validate_detector_type(detector_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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


def _split_chronological(df: pd.DataFrame, train_ratio: float = 0.6) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean = df.copy().reset_index(drop=True)
    if "timestep" not in clean.columns:
        clean["timestep"] = np.arange(len(clean))
    if "value" not in clean.columns:
        numeric_cols = [c for c in clean.select_dtypes(include=[np.number]).columns if c != "timestep"]
        if not numeric_cols:
            raise HTTPException(status_code=400, detail="Telemetry file has no numeric value column")
        clean["value"] = clean[numeric_cols[0]].astype(float)
    split_idx = max(10, min(len(clean) - 5, int(len(clean) * train_ratio)))
    return clean.iloc[:split_idx].copy(), clean.iloc[split_idx:].copy()


def _format_response(
    source_label: str,
    source_type: str,
    disclosure: str,
    is_simulated: bool,
    train_df: pd.DataFrame,
    test_df_raw: pd.DataFrame,
    detector_type: str,
    threshold_pct: float,
    condition: str,
    full_df: Optional[pd.DataFrame] = None,
) -> dict:
    signal_integrity = compute_signal_integrity(
        raw_test_df=test_df_raw,
        train_df=train_df,
        value_col="value",
        condition=condition,
    )
    train_imp, test_imp = fit_and_apply_train_imputation(train_df, test_df_raw)

    preds_df, metrics = run_detectors(
        train_df=train_imp,
        test_df=test_imp,
        detector_type=detector_type,
        threshold_pct=threshold_pct,
    )

    window_df = preds_df.tail(200).copy()
    triage_log, root_cause, multi_channel = extract_triage_and_rca(
        preds_df=preds_df,
        full_df=full_df if full_df is not None else pd.concat([train_imp, test_imp], ignore_index=True),
    )
    predictive_health = build_predictive_health(
        test_df=test_imp,
        preds_df=preds_df,
    )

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

    train_df, test_df, is_synthetic = load_benchmark_channel(validated_channel)
    test_df_raw = inject_degraded_condition(test_df, condition=validated_condition, value_col="value")

    channel_meta = BENCHMARK_CHANNELS.get(validated_channel, validated_channel)
    label = (
        f"Synthetic Demo Data · Offline Fallback ({validated_channel})"
        if is_synthetic
        else f"NASA Benchmark · {channel_meta}"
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
        train_df=train_df,
        test_df_raw=test_df_raw,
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

    rng = np.random.default_rng(7)
    n = 400
    t = np.arange(n)
    soc = 88.0 - 0.03 * t + rng.normal(0, 0.25, size=n)
    voltage = 28.2 - 0.004 * t + rng.normal(0, 0.05, size=n)
    temperature = 22.0 + 0.015 * t + rng.normal(0, 0.2, size=n)

    # Inject gradual discharge / thermal fault in tail
    soc[310:] -= np.linspace(1.5, 14.0, n - 310)
    voltage[310:] -= np.linspace(0.4, 2.6, n - 310)
    temperature[310:] += np.linspace(1.0, 9.5, n - 310)

    df = pd.DataFrame(
        {
            "timestep": t,
            "value": soc,
            "battery_pct": soc,
            "voltage": voltage,
            "temperature": temperature,
        }
    )
    train_df, test_df = _split_chronological(df, train_ratio=0.6)
    test_df_raw = inject_degraded_condition(test_df, condition=validated_condition, value_col="value")

    return _format_response(
        source_label="Simulated Power / Thermal Bus Demo",
        source_type="simulated_demo",
        disclosure="Clearly labelled simulated spacecraft power/thermal telemetry. Not live downlink.",
        is_simulated=True,
        train_df=train_df,
        test_df_raw=test_df_raw,
        detector_type=validated_detector,
        threshold_pct=threshold_pct,
        condition=validated_condition,
        full_df=df,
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
        if (file.filename or "").lower().endswith(".parquet"):
            import io

            df = pd.read_parquet(io.BytesIO(raw_bytes))
        else:
            import io

            df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse telemetry file: {exc}") from exc

    if len(df) < 20:
        raise HTTPException(status_code=400, detail="Telemetry file must contain at least 20 rows")

    train_df, test_df = _split_chronological(df, train_ratio=0.6)
    test_df_raw = inject_degraded_condition(test_df, condition=validated_condition, value_col="value")

    return _format_response(
        source_label=f"Uploaded Telemetry ({file.filename})",
        source_type="customer_upload",
        disclosure="User-uploaded telemetry file with causal train/test split and signal integrity audit.",
        is_simulated=False,
        train_df=train_df,
        test_df_raw=test_df_raw,
        detector_type=validated_detector,
        threshold_pct=threshold_pct,
        condition=validated_condition,
        full_df=df,
    )
