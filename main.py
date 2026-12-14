import io
import os
import re
import logging
import pandas as pd
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Depends, Header
from fastapi.middleware.cors import CORSMiddleware

from telemanom_engine import (
    ALLOWED_DETECTORS,
    BENCHMARK_CHANNELS,
    SUBSYSTEM_KEYWORD_MAP,
    evaluate_benchmark_channels,
    evaluate_predictions,
    generate_simulated_health_telemetry,
    load_channel_data,
    run_detectors,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("antellay-aegis")

app = FastAPI(
    title="ANTELLAY AEGIS Telemetry API",
    version="2.2.0",
    description="Satellite telemetry anomaly detection, root-cause hypothesis generation, and predictive health API.",
)

ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,https://antellay-ui.vercel.app"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in ALLOWED_ORIGINS],
    allow_origin_regex=r"https://antellay-.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
UPLOAD_CHUNK_SIZE = 65536  # 64 KB
MIN_UPLOAD_ROWS = 30
MIN_TRAIN_ROWS = 18
MIN_TEST_ROWS = 12
CHANNEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
AEGIS_API_KEY = os.getenv("AEGIS_API_KEY", "").strip()


def verify_api_key(x_api_key: str | None = Header(default=None)):
    """Enforce X-API-Key authentication when AEGIS_API_KEY is configured."""
    if AEGIS_API_KEY and x_api_key != AEGIS_API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: missing or invalid X-API-Key header.",
        )


def validate_channel_id(channel: str) -> str:
    clean = (channel or "").strip()
    if not CHANNEL_ID_PATTERN.match(clean) or clean not in BENCHMARK_CHANNELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid channel ID '{channel}'. Allowed channels: {sorted(BENCHMARK_CHANNELS)}",
        )
    return clean


def validate_detector_type(detector_type: str) -> str:
    if detector_type not in ALLOWED_DETECTORS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported detector_type '{detector_type}'. Allowed detectors: {sorted(ALLOWED_DETECTORS)}",
        )
    return detector_type


async def read_upload_with_limit(upload: UploadFile, max_bytes: int = MAX_FILE_SIZE_BYTES) -> bytes:
    """Stream uploaded file in chunks and abort immediately if size exceeds max_bytes."""
    chunks = []
    total_bytes = 0
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds {max_bytes // (1024 * 1024)} MB limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "antellay-aegis-backend",
        "version": "2.2.0",
        "auth_enabled": bool(AEGIS_API_KEY),
    }


@app.get("/channels", dependencies=[Depends(verify_api_key)])
def list_channels():
    return {"channels": BENCHMARK_CHANNELS}


@app.get("/benchmark-summary", dependencies=[Depends(verify_api_key)])
def benchmark_summary(
    channels: str = Query(default="P-1,S-1,E-1,T-1"),
    detector_type: str = Query(default="Isolation Forest (Unsupervised ML)"),
    threshold_pct: float = Query(default=2.0, ge=0.5, le=10.0),
):
    validate_detector_type(detector_type)
    raw_list = [c.strip() for c in channels.split(",") if c.strip()]
    if not raw_list:
        raise HTTPException(status_code=400, detail="Provide at least one benchmark channel ID.")
    channel_list = [validate_channel_id(c) for c in raw_list]

    results = evaluate_benchmark_channels(
        channels=channel_list,
        detector_type=detector_type,
        threshold_pct=threshold_pct,
    )
    return {
        "status": "success",
        "detector_type": detector_type,
        "threshold_pct": threshold_pct,
        "evaluation_method": (
            "Held-out Telemanom test split; pointwise precision/recall/F1/FPR + sequence catch rate & detection delay"
        ),
        "results": results,
    }


def prepare_dataframe_for_split(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if df is None or df.empty:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    df = df.dropna(how="all").dropna(axis=1, how="all")
    if df.empty:
        raise HTTPException(status_code=400, detail="No valid data found after removing empty rows/columns.")

    if "timestep" in df.columns:
        df = df.drop_duplicates(subset=["timestep"]).sort_values("timestep").reset_index(drop=True)
    elif "timestamp" in df.columns:
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        df["timestep"] = range(len(df))
    else:
        df["timestep"] = range(len(df))

    if len(df) < MIN_UPLOAD_ROWS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Insufficient rows for leak-free train/test split: got {len(df)} valid rows, "
                f"minimum required is {MIN_UPLOAD_ROWS}."
            ),
        )

    if "Ground_Truth" in df.columns and "ground_truth" not in df.columns:
        df["ground_truth"] = df["Ground_Truth"]

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    reserved_cols = {"timestep", "Predicted_Anomaly", "Anomaly_Score", "ground_truth", "Ground_Truth"}
    feature_cols = [c for c in numeric_cols if c not in reserved_cols]
    if not feature_cols:
        raise HTTPException(status_code=400, detail="File must contain at least one numeric telemetry column.")

    return df, feature_cols


def fit_and_apply_train_imputation(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strictly causal imputation: forward-fill past observations only, then impute remaining NaNs with train medians."""
    train_out = train_df.copy()
    test_out = test_df.copy()

    train_medians = train_out[feature_cols].median(numeric_only=True).fillna(0.0)
    train_out[feature_cols] = train_out[feature_cols].ffill().fillna(train_medians).fillna(0.0)
    test_out[feature_cols] = test_out[feature_cols].ffill().fillna(train_medians).fillna(0.0)

    if "value" not in train_out.columns:
        primary_col = feature_cols[0]
        train_out["value"] = train_out[primary_col]
        test_out["value"] = test_out[primary_col]
    else:
        val_fallback = float(train_medians.get("value", 0.0))
        train_out["value"] = train_out["value"].ffill().fillna(val_fallback)
        test_out["value"] = test_out["value"].ffill().fillna(val_fallback)

    return train_out, test_out


def build_predictive_health(df: pd.DataFrame, is_simulated: bool = False) -> dict:
    lower_map = {c.lower(): c for c in df.columns}
    battery_col = next(
        (lower_map[k] for k in ["battery_pct", "battery", "soc", "state_of_charge"] if k in lower_map),
        None,
    )

    if not battery_col:
        return {
            "available": False,
            "is_simulated": is_simulated,
            "battery_level": "N/A",
            "time_to_critical": "N/A",
            "risk_level": "N/A",
            "limitation": "Battery/SoC telemetry column not present in this dataset.",
        }

    series = pd.to_numeric(df[battery_col], errors="coerce").dropna()
    if series.empty:
        return {
            "available": False,
            "is_simulated": is_simulated,
            "battery_level": "N/A",
            "time_to_critical": "N/A",
            "risk_level": "N/A",
            "limitation": f"Column '{battery_col}' has only missing/non-numeric entries.",
        }

    current_val = float(series.iloc[-1])
    if len(series) < 10:
        return {
            "available": True,
            "is_simulated": is_simulated,
            "battery_level": f"{current_val:.1f}%",
            "time_to_critical": "N/A (Short Series)",
            "risk_level": "INSUFFICIENT DATA",
            "limitation": "Requires at least 10 valid samples for OLS trend estimate; human review required.",
        }

    window = series.iloc[-20:].to_numpy(dtype=float)
    x_idx = np.arange(len(window), dtype=float)
    slope, intercept = np.polyfit(x_idx, window, 1)
    slope = float(slope)
    residuals = window - (slope * x_idx + intercept)
    residual_std = float(np.std(residuals))
    noise_std = float(np.std(np.diff(window)))

    if abs(slope) <= 0.02 and noise_std <= 0.05:
        ttc = "Steady / Constant"
        risk = "HIGH RISK" if current_val < 40.0 else "LOW RISK"
    elif slope > 0.02:
        ttc = "Charging / Increasing"
        risk = "LOW RISK"
    elif current_val <= 40.0:
        ttc = "0 steps (Below 40% critical floor)"
        risk = "HIGH RISK"
    else:
        steps_to_40 = max(1, int(np.ceil((current_val - 40.0) / abs(slope))))
        ttc = f"~ {steps_to_40} steps"
        risk = "HIGH RISK" if steps_to_40 < 20 else "MODERATE"

    noise_note = f" High trend dispersion (residual std={residual_std:.2f})." if residual_std > 1.5 else ""
    sim_note = " Simulated telemetry values/estimates; not live spacecraft data." if is_simulated else ""

    return {
        "available": True,
        "is_simulated": is_simulated,
        "battery_level": f"{current_val:.1f}%",
        "time_to_critical": ttc,
        "risk_level": risk,
        "limitation": (
            f"OLS linear trend over {len(window)} samples (slope={slope:.3f}/step; prototype estimate requiring human review)."
            f"{noise_note}{sim_note}"
        ),
    }


def extract_triage_and_rca(out_df: pd.DataFrame, df: pd.DataFrame) -> tuple[dict, list]:
    anomalies = out_df[out_df["Predicted_Anomaly"] == 1]
    lower_cols = [c.lower() for c in df.columns]

    mc_summary = out_df.attrs.get("multi_channel_summary", {})
    z_lookup = {
        item["channel"]: float(item.get("mean_abs_z", 0.0))
        for item in mc_summary.get("top_contributors", [])
    }

    matched_subsystems = []
    for subsystem, keywords in SUBSYSTEM_KEYWORD_MAP.items():
        matching_cols = [c for c in df.columns if any(kw in c.lower() for kw in keywords)]
        if matching_cols:
            # Weight subsystem score by statistical deviation magnitude (|Z|) + channel coverage
            z_evidence = sum(z_lookup.get(c, 0.0) for c in matching_cols)
            combined_score = round(z_evidence + len(matching_cols), 2)
            matched_subsystems.append({
                "subsystem": subsystem,
                "supporting_channels": matching_cols,
                "score": combined_score,
                "z_evidence_sum": round(z_evidence, 2),
                "uncertainty": (
                    "Moderate — statistical |Z| deviation + domain channel mapping (prototype hypothesis)"
                    if z_evidence > 0
                    else "High — metadata mapping only without anomalous channel |Z| elevation"
                ),
            })

    matched_subsystems.sort(key=lambda item: item["score"], reverse=True)

    if not matched_subsystems:
        has_generic_val = any(k in lower_cols for k in ["value"])
        ranked_hypotheses = [{
            "subsystem": "Anonymized / Insufficient Subsystem Metadata",
            "supporting_channels": ["value"] if has_generic_val else list(df.columns[:3]),
            "score": 0,
            "z_evidence_sum": 0.0,
            "uncertainty": "High — dimensionless/anonymized telemetry lacks physical subsystem tags",
        }]
        primary_suspect = "Anonymized / Insufficient Subsystem Metadata"
    else:
        ranked_hypotheses = matched_subsystems
        primary_suspect = ranked_hypotheses[0]["subsystem"]

    if anomalies.empty:
        return (
            {
                "status": "nominal",
                "is_hypothesis": True,
                "disclaimer": "AI/statistical hypothesis requiring human engineering review — not a confirmed fault.",
                "primary_suspect": "None detected",
                "ranked_hypotheses": ranked_hypotheses,
                "evidence": ["No anomalous intervals exceeded the calibrated threshold."],
                "triage_action": "Continue nominal monitoring.",
            },
            [],
        )

    latest_anom = anomalies.iloc[-1]
    triage_cols = [
        c for c in [
            "timestep", "value", "baseline_value", "Anomaly_Score", "Severity",
            "Anomaly_Pattern", "Pattern_Evidence", "Supporting_Evidence",
            "Hypothesis", "Triage_Action", "ground_truth"
        ]
        if c in anomalies.columns
    ]
    triage_log = anomalies[triage_cols].tail(15).to_dict(orient="records")

    root_cause = {
        "status": "hypothesis",
        "is_hypothesis": True,
        "disclaimer": "AI/statistical hypothesis requiring human engineering review — not a confirmed fault.",
        "primary_suspect": primary_suspect,
        "ranked_hypotheses": ranked_hypotheses,
        "evidence": [
            str(latest_anom.get("Pattern_Evidence", "Window pattern evidence recorded.")),
            str(latest_anom.get("Supporting_Evidence", "Statistical deviation detected.")),
            str(latest_anom.get("Hypothesis", "Correlated channel anomaly hypothesis.")),
        ],
        "triage_action": str(latest_anom.get("Triage_Action", "Human review required before action.")),
    }
    return root_cause, triage_log


@app.get("/run-inference", dependencies=[Depends(verify_api_key)])
def analyze_benchmark(
    channel: str = Query(default="P-1"),
    detector_type: str = Query(default="Isolation Forest (Unsupervised ML)"),
    threshold_pct: float = Query(default=1.0, ge=0.5, le=10.0),
):
    channel = validate_channel_id(channel)
    detector_type = validate_detector_type(detector_type)

    try:
        logger.info(f"Benchmark inference: channel={channel}, model={detector_type}, thresh={threshold_pct}")
        bundle = load_channel_data(channel)
        out_df = run_detectors(
            bundle["train_df"],
            bundle["test_df"],
            bundle["feature_cols"],
            detector_type=detector_type,
            threshold_pct=threshold_pct,
        )
        metrics = evaluate_predictions(out_df, bundle["anomaly_sequences"])
        root_cause, triage_log = extract_triage_and_rca(out_df, bundle["test_df"])

        pred_cols = [
            c for c in [
                "timestep", "value", "baseline_value", "Predicted_Anomaly",
                "Anomaly_Score", "Severity", "Anomaly_Pattern", "ground_truth"
            ]
            if c in out_df.columns
        ]

        return {
            "status": "success",
            "data_source": {
                "type": "synthetic_demo" if bundle.get("is_synthetic") else "public_benchmark",
                "label": (
                    f"Synthetic Demo Data · Offline Fallback ({channel})"
                    if bundle.get("is_synthetic")
                    else f"NASA Telemanom Public Benchmark ({bundle['spacecraft']} · {channel})"
                ),
                "is_live": False,
                "is_simulated": bool(bundle.get("is_synthetic")),
                "spacecraft": bundle["spacecraft"],
                "channel": channel,
                "disclosure": (
                    "Offline synthetic fallback telemetry with an injected anomaly. Not live spacecraft data."
                    if bundle.get("is_synthetic")
                    else "Anonymized, dimensionless public benchmark telemetry. Not a live spacecraft feed."
                ),
            },
            "metrics": metrics,
            "multi_channel": out_df.attrs.get("multi_channel_summary", {}),
            "predictions": out_df[pred_cols].tail(200).to_dict(orient="records"),
            "root_cause": root_cause,
            "triage_log": triage_log,
            "predictive_health": build_predictive_health(
                bundle["test_df"], is_simulated=bool(bundle.get("is_synthetic"))
            ),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Benchmark inference failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/simulated-health-demo", dependencies=[Depends(verify_api_key)])
def run_simulated_health_demo(
    detector_type: str = Query(default="Isolation Forest (Unsupervised ML)"),
    threshold_pct: float = Query(default=2.0, ge=0.5, le=10.0),
):
    detector_type = validate_detector_type(detector_type)

    sim_df = generate_simulated_health_telemetry(120)
    raw_df, feature_cols = prepare_dataframe_for_split(sim_df)
    split_idx = int(len(raw_df) * 0.6)
    split_idx = max(MIN_TRAIN_ROWS, min(split_idx, len(raw_df) - MIN_TEST_ROWS))
    train_df, test_df = fit_and_apply_train_imputation(raw_df.iloc[:split_idx], raw_df.iloc[split_idx:], feature_cols)

    out_df = run_detectors(train_df, test_df, feature_cols, detector_type=detector_type, threshold_pct=threshold_pct)
    out_df["ground_truth"] = test_df["ground_truth"].fillna(0).astype(int).values
    gt_vals = test_df["ground_truth"].fillna(0).astype(int).to_numpy()
    step_vals = test_df["timestep"].to_numpy()
    sequences = []
    start_step = None

    for idx, flag in enumerate(gt_vals):
        if flag == 1 and start_step is None:
            start_step = int(step_vals[idx])
        elif flag == 0 and start_step is not None:
            sequences.append([start_step, int(step_vals[idx - 1])])
            start_step = None

    if start_step is not None:
        sequences.append([start_step, int(step_vals[-1])])

    metrics = evaluate_predictions(out_df, sequences)
    root_cause, triage_log = extract_triage_and_rca(out_df, test_df)

    pred_cols = [
        c for c in [
            "timestep", "value", "baseline_value", "Predicted_Anomaly",
            "Anomaly_Score", "Severity", "Anomaly_Pattern", "ground_truth"
        ]
        if c in out_df.columns
    ]

    return {
        "status": "success",
        "data_source": {
            "type": "simulated_demo",
            "label": "Simulated Telemetry Demo (Battery / Voltage / Thermal)",
            "is_live": False,
            "is_simulated": True,
            "spacecraft": "Simulated Prototype Bus",
            "channel": "SIM-PWR-THM",
            "disclosure": (
                "Clearly labelled simulated telemetry for prototype demonstration only. "
                "Not real or live spacecraft data."
            ),
        },
        "metrics": metrics,
        "multi_channel": out_df.attrs.get("multi_channel_summary", {}),
        "predictions": out_df[pred_cols].tail(200).to_dict(orient="records"),
        "root_cause": root_cause,
        "triage_log": triage_log,
        "predictive_health": build_predictive_health(test_df, is_simulated=True),
    }


@app.post("/upload-telemetry", dependencies=[Depends(verify_api_key)])
async def upload_custom_telemetry(
    file: UploadFile = File(...),
    detector_type: str = Query(default="Isolation Forest (Unsupervised ML)"),
    threshold_pct: float = Query(default=1.0, ge=0.5, le=10.0),
):
    detector_type = validate_detector_type(detector_type)

    filename = file.filename or ""
    if not (filename.endswith(".csv") or filename.endswith(".parquet")):
        raise HTTPException(status_code=400, detail="Only .csv and .parquet files are supported.")

    contents = await read_upload_with_limit(file, MAX_FILE_SIZE_BYTES)

    try:
        df = pd.read_csv(io.BytesIO(contents)) if filename.endswith(".csv") else pd.read_parquet(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {str(e)}")

    raw_df, feature_cols = prepare_dataframe_for_split(df)

    split_idx = int(len(raw_df) * 0.6)
    split_idx = max(MIN_TRAIN_ROWS, min(split_idx, len(raw_df) - MIN_TEST_ROWS))
    train_raw = raw_df.iloc[:split_idx].copy()
    test_raw = raw_df.iloc[split_idx:].copy()

    train_df, test_df = fit_and_apply_train_imputation(train_raw, test_raw, feature_cols)
    out_df = run_detectors(train_df, test_df, feature_cols, detector_type=detector_type, threshold_pct=threshold_pct)
    has_ground_truth = "ground_truth" in test_df.columns

    if has_ground_truth:
        out_df["ground_truth"] = test_df["ground_truth"].fillna(0).astype(int).values
        gt_vals = test_df["ground_truth"].fillna(0).astype(int).to_numpy()
        step_vals = test_df["timestep"].to_numpy()
        sequences = []
        start_step = None

        for idx, flag in enumerate(gt_vals):
            if flag == 1 and start_step is None:
                start_step = int(step_vals[idx])
            elif flag == 0 and start_step is not None:
                sequences.append([start_step, int(step_vals[idx - 1])])
                start_step = None

        if start_step is not None:
            sequences.append([start_step, int(step_vals[-1])])

        metrics = evaluate_predictions(out_df, sequences)
        disclosure = "User-uploaded telemetry file with ground-truth labels — supervised metrics dynamically computed."
    else:
        metrics = {
            "precision": None,
            "recall": None,
            "f1": None,
            "fpr": None,
            "detected_sequences": None,
            "total_sequences": None,
            "mean_detection_delay": "N/A",
        }
        disclosure = "User-uploaded telemetry file without ground-truth labels — supervised metrics are N/A."

    root_cause, triage_log = extract_triage_and_rca(out_df, test_df)

    pred_cols = [
        c for c in [
            "timestep", "value", "baseline_value", "Predicted_Anomaly",
            "Anomaly_Score", "Severity", "Anomaly_Pattern", "ground_truth"
        ]
        if c in out_df.columns
    ]

    return {
        "status": "success",
        "data_source": {
            "type": "customer_upload",
            "label": f"Uploaded Telemetry ({filename})",
            "is_live": False,
            "is_simulated": False,
            "disclosure": disclosure,
        },
        "metrics": metrics,
        "multi_channel": out_df.attrs.get("multi_channel_summary", {}),
        "predictions": out_df[pred_cols].tail(200).to_dict(orient="records"),
        "root_cause": root_cause,
        "triage_log": triage_log,
        "predictive_health": build_predictive_health(test_df, is_simulated=False),
    }
