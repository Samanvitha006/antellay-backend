import ast
import json
import os
import re
import urllib.request
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "telemetry_cache")
os.makedirs(DATA_DIR, exist_ok=True)

ALLOWED_DETECTORS = {
    "Isolation Forest (Unsupervised ML)",
    "Rolling Robust Baseline",
}

CHANNEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

BENCHMARK_CHANNELS = {
    "P-1": {"spacecraft": "SMAP", "description": "Power Subsystem Bus Current/Voltage"},
    "S-1": {"spacecraft": "SMAP", "description": "Solar Array Telemetry"},
    "E-1": {"spacecraft": "SMAP", "description": "Environmental / Thermal Sensor"},
    "T-1": {"spacecraft": "MSL", "description": "Thermal Control Loop"},
    "M-1": {"spacecraft": "MSL", "description": "Mobility / Actuator Telemetry"},
    "F-1": {"spacecraft": "MSL", "description": "Flight Avionics Bus"},
}

SUBSYSTEM_KEYWORD_MAP = {
    "Power / Battery Subsystem": ["voltage", "bus_v", "battery", "soc", "state_of_charge", "current", "power", "solar"],
    "Thermal Control Subsystem": ["temp", "thermal", "heater", "radiator", "coolant"],
    "Attitude & Orbit Control (ADCS)": ["gyro", "wheel", "attitude", "star", "magnetorquer", "momentum"],
    "Telemetry, Tracking & Command (TT&C)": ["rf", "signal", "transponder", "antenna", "snr", "link"],
    "Propulsion / Thruster Subsystem": ["prop", "thruster", "fuel", "tank", "pressure", "valve"],
}

BASE_TELEMANOM_URL = "https://raw.githubusercontent.com/khundman/telemanom/master/data"
LABELS_URL = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"


def _resolve_safe_cache_path(filename: str) -> str:
    """Resolve filename strictly inside DATA_DIR to block path traversal."""
    base_dir = os.path.realpath(DATA_DIR)
    candidate = os.path.realpath(os.path.join(base_dir, filename))
    if os.path.commonpath([base_dir, candidate]) != base_dir:
        raise ValueError(f"Unsafe cache path rejected: {filename}")
    return candidate


def _validate_channel(chan_id: str) -> str:
    clean = (chan_id or "").strip()
    if not CHANNEL_ID_PATTERN.match(clean) or clean not in BENCHMARK_CHANNELS:
        raise ValueError(f"Invalid or unsupported channel ID: '{chan_id}'")
    return clean


def _provenance_path(chan_id: str) -> str:
    safe_chan = _validate_channel(chan_id)
    return _resolve_safe_cache_path(f"provenance_{safe_chan}.json")


def _write_provenance(chan_id: str, is_synthetic: bool, spacecraft: str) -> None:
    payload = {
        "channel": chan_id,
        "spacecraft": spacecraft,
        "is_synthetic": bool(is_synthetic),
        "source_type": "synthetic_demo" if is_synthetic else "public_benchmark",
    }
    with open(_provenance_path(chan_id), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _read_provenance(chan_id: str) -> dict | None:
    path = _provenance_path(chan_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _generate_synthetic_channel(chan_id: str, n_train: int = 800, n_test: int = 500) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    rng = np.random.default_rng(abs(hash(chan_id)) % (2**32))
    t_train = np.arange(n_train)
    train_vals = 0.5 * np.sin(2 * np.pi * t_train / 60.0) + rng.normal(0, 0.08, n_train)

    t_test = np.arange(n_test)
    test_vals = 0.5 * np.sin(2 * np.pi * (t_test + n_train) / 60.0) + rng.normal(0, 0.08, n_test)
    gt = np.zeros(n_test, dtype=int)

    # Inject a realistic multi-point gradual drift + shift event
    anom_start, anom_end = 280, 310
    drift = np.linspace(0.0, 2.2, anom_end - anom_start + 1)
    test_vals[anom_start : anom_end + 1] += drift
    gt[anom_start : anom_end + 1] = 1

    train_df = pd.DataFrame({"timestep": t_train, "value": train_vals})
    test_df = pd.DataFrame({"timestep": t_test, "value": test_vals, "ground_truth": gt})
    return train_df, test_df, [[anom_start, anom_end]]


def load_channel_data(chan_id: str) -> dict:
    chan_id = _validate_channel(chan_id)
    meta = BENCHMARK_CHANNELS[chan_id]
    spacecraft = meta["spacecraft"]

    train_path = _resolve_safe_cache_path(f"{chan_id}_train.parquet")
    test_path = _resolve_safe_cache_path(f"{chan_id}_test.parquet")
    seq_path = _resolve_safe_cache_path(f"{chan_id}_sequences.json")

    if os.path.exists(train_path) and os.path.exists(test_path) and os.path.exists(seq_path):
        train_df = pd.read_parquet(train_path)
        test_df = pd.read_parquet(test_path)
        with open(seq_path, "r", encoding="utf-8") as f:
            sequences = json.load(f)
        prov = _read_provenance(chan_id)
        is_synthetic = True if prov is None else bool(prov.get("is_synthetic", True))
        return {
            "channel": chan_id,
            "spacecraft": spacecraft,
            "train_df": train_df,
            "test_df": test_df,
            "anomaly_sequences": sequences,
            "feature_cols": ["value"],
            "is_synthetic": is_synthetic,
        }

    try:
        train_npy_path = _resolve_safe_cache_path(f"{chan_id}_train.npy")
        test_npy_path = _resolve_safe_cache_path(f"{chan_id}_test.npy")
        labels_csv_path = _resolve_safe_cache_path("labeled_anomalies.csv")

        urllib.request.urlretrieve(f"{BASE_TELEMANOM_URL}/train/{chan_id}.npy", train_npy_path)
        urllib.request.urlretrieve(f"{BASE_TELEMANOM_URL}/test/{chan_id}.npy", test_npy_path)
        if not os.path.exists(labels_csv_path):
            urllib.request.urlretrieve(LABELS_URL, labels_csv_path)

        train_arr = np.load(train_npy_path)
        test_arr = np.load(test_npy_path)
        train_series = train_arr[:, 0] if train_arr.ndim > 1 else train_arr
        test_series = test_arr[:, 0] if test_arr.ndim > 1 else test_arr

        labels_df = pd.read_csv(labels_csv_path)
        row = labels_df[labels_df["chan_id"] == chan_id]
        sequences = ast.literal_eval(row.iloc[0]["anomaly_sequences"]) if not row.empty else []

        gt = np.zeros(len(test_series), dtype=int)
        for start, end in sequences:
            gt[int(start) : int(end) + 1] = 1

        train_df = pd.DataFrame({"timestep": np.arange(len(train_series)), "value": train_series})
        test_df = pd.DataFrame({"timestep": np.arange(len(test_series)), "value": test_series, "ground_truth": gt})
        is_synthetic = False
    except Exception:
        train_df, test_df, sequences = _generate_synthetic_channel(chan_id)
        is_synthetic = True

    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)
    with open(seq_path, "w", encoding="utf-8") as f:
        json.dump(sequences, f)
    _write_provenance(chan_id, is_synthetic=is_synthetic, spacecraft=spacecraft)

    return {
        "channel": chan_id,
        "spacecraft": spacecraft,
        "train_df": train_df,
        "test_df": test_df,
        "anomaly_sequences": sequences,
        "feature_cols": ["value"],
        "is_synthetic": is_synthetic,
    }


def generate_simulated_health_telemetry(n_rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    t = np.arange(n_rows)
    battery = 92.0 - 0.12 * t + rng.normal(0, 0.25, n_rows)
    bus_voltage = 28.4 - 0.01 * t + rng.normal(0, 0.08, n_rows)
    temperature = 24.0 + 0.04 * t + rng.normal(0, 0.35, n_rows)
    gt = np.zeros(n_rows, dtype=int)

    # Inject correlated power/thermal degradation near end of test window
    fault_start = int(n_rows * 0.82)
    fault_len = n_rows - fault_start
    battery[fault_start:] -= np.linspace(1.5, 22.0, fault_len)
    bus_voltage[fault_start:] -= np.linspace(0.6, 4.8, fault_len)
    temperature[fault_start:] += np.linspace(1.2, 14.5, fault_len)
    gt[fault_start:] = 1

    return pd.DataFrame({
        "timestep": t,
        "value": np.round(battery, 3),
        "battery_pct": np.round(np.clip(battery, 5.0, 100.0), 3),
        "bus_voltage_v": np.round(bus_voltage, 3),
        "temperature_c": np.round(temperature, 3),
        "ground_truth": gt,
    })


def _preprocess_train_test_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, RobustScaler]:
    """Single leak-free scaling path: fit RobustScaler on training rows only."""
    scaler = RobustScaler()
    X_train = scaler.fit_transform(train_df[feature_cols].to_numpy(dtype=float))
    X_test = scaler.transform(test_df[feature_cols].to_numpy(dtype=float))
    return X_train, X_test, scaler


def _classify_window_pattern(window_vals: np.ndarray, baseline_std: float) -> tuple[str, str]:
    if len(window_vals) < 3:
        return "Unusual Variance", "Short window sample."

    diffs = np.abs(np.diff(window_vals))
    max_jump = float(np.max(diffs))
    median_jump = float(np.median(diffs)) + 1e-6
    x = np.arange(len(window_vals), dtype=float)
    slope = float(np.polyfit(x, window_vals, 1)[0])
    window_shift = float(np.mean(window_vals[-3:]) - np.mean(window_vals[:3]))
    std_ratio = float(np.std(window_vals)) / (baseline_std + 1e-6)

    if max_jump > max(4.0 * median_jump, 2.5 * (baseline_std + 1e-6)):
        return (
            "Sudden Spike",
            f"Single-step jump ({max_jump:.3f}) exceeded {max_jump / median_jump:.1f}x median step change.",
        )
    if abs(slope) > 0.15 * (baseline_std + 1e-6) and abs(window_shift) > 1.2 * (baseline_std + 1e-6):
        return (
            "Gradual Drift",
            f"Consistent directional trend (slope={slope:.3f}/step, window shift={window_shift:.3f}).",
        )
    if abs(window_shift) > 1.5 * (baseline_std + 1e-6):
        return (
            "Sustained Shift",
            f"Persistent level offset (window shift={window_shift:.3f}) relative to baseline dispersion.",
        )
    return (
        "Unusual Variance",
        f"Rolling window std/baseline std ratio = {std_ratio:.2f}x over last {len(window_vals)} steps.",
    )


def _compute_multi_channel_summary(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    pred_flags: np.ndarray,
) -> dict:
    is_multi = len(feature_cols) > 1
    train_means = train_df[feature_cols].mean()
    train_stds = train_df[feature_cols].std().replace(0, 1e-6).fillna(1e-6)

    anom_mask = pred_flags == 1
    target_df = test_df.loc[anom_mask, feature_cols] if np.any(anom_mask) else test_df[feature_cols]
    abs_z = ((target_df - train_means) / train_stds).abs().mean()
    total_z = float(abs_z.sum()) + 1e-9

    contributors = []
    for col in feature_cols:
        z_val = float(abs_z.get(col, 0.0))
        contributors.append({
            "channel": col,
            "mean_abs_z": round(z_val, 2),
            "contribution_pct": round((z_val / total_z) * 100.0, 1),
        })
    contributors.sort(key=lambda item: item["mean_abs_z"], reverse=True)

    correlated_pairs = []
    if is_multi and len(test_df) >= 5:
        corr_mat = test_df[feature_cols].corr().fillna(0.0)
        for i in range(len(feature_cols)):
            for j in range(i + 1, len(feature_cols)):
                r_val = float(corr_mat.iloc[i, j])
                if abs(r_val) >= 0.65:
                    correlated_pairs.append({
                        "channels": [feature_cols[i], feature_cols[j]],
                        "correlation": round(r_val, 3),
                    })

    return {
        "is_multi_channel": is_multi,
        "channel_count": len(feature_cols),
        "top_contributors": contributors,
        "correlated_pairs": correlated_pairs,
        "caveat": (
            "Multi-channel contribution and correlation computed across telemetry columns (prototype statistical evidence)."
            if is_multi
            else "Single-channel input: cross-channel correlation is unavailable."
        ),
    }


def run_detectors(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    detector_type: str = "Isolation Forest (Unsupervised ML)",
    threshold_pct: float = 1.0,
) -> pd.DataFrame:
    if detector_type not in ALLOWED_DETECTORS:
        raise ValueError(f"Unsupported detector_type '{detector_type}'. Allowed: {sorted(ALLOWED_DETECTORS)}")

    X_train, X_test, _ = _preprocess_train_test_features(train_df, test_df, feature_cols)
    out_df = test_df.copy().reset_index(drop=True)

    primary_col = "value" if "value" in out_df.columns else feature_cols[0]
    train_primary = pd.to_numeric(train_df[primary_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    test_primary = pd.to_numeric(out_df[primary_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    train_med = float(np.median(train_primary))
    train_mad = float(np.median(np.abs(train_primary - train_med))) * 1.4826 + 1e-6

    # Causal rolling baseline using past test observations seeded by training median
    rolling_baseline = np.empty_like(test_primary)
    for i in range(len(test_primary)):
        if i == 0:
            rolling_baseline[i] = train_med
        else:
            start = max(0, i - 12)
            rolling_baseline[i] = float(np.median(test_primary[start:i]))

    if detector_type == "Rolling Robust Baseline":
        train_scores = np.abs(train_primary - train_med) / train_mad
        test_scores = np.abs(test_primary - rolling_baseline) / train_mad
        calib_thresh = float(np.percentile(train_scores, 100.0 - threshold_pct))
    else:
        contamination = min(0.25, max(0.005, threshold_pct / 100.0))
        model = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=42,
        )
        model.fit(X_train)
        train_scores = -model.score_samples(X_train)
        test_scores = -model.score_samples(X_test)
        calib_thresh = float(np.percentile(train_scores, 100.0 - threshold_pct))

    pred_flags = (test_scores > calib_thresh).astype(int)
    high_thresh = float(np.percentile(train_scores, 99.8)) if len(train_scores) > 0 else calib_thresh * 1.25

    train_means = train_df[feature_cols].mean()
    train_stds = train_df[feature_cols].std().replace(0, 1e-6).fillna(1e-6)

    severities, patterns, pat_evidences, sup_evidences, hypotheses, actions = [], [], [], [], [], []
    for i in range(len(out_df)):
        score = float(test_scores[i])
        if pred_flags[i] == 0:
            severities.append("Nominal")
            patterns.append("Nominal")
            pat_evidences.append("")
            sup_evidences.append("")
            hypotheses.append("")
            actions.append("")
            continue

        sev = "High" if score >= max(high_thresh, calib_thresh * 1.15) else "Medium"
        win_start = max(0, i - 8)
        pat_label, pat_ev = _classify_window_pattern(test_primary[win_start : i + 1], train_mad)

        row_z = ((out_df.loc[i, feature_cols] - train_means) / train_stds).abs().sort_values(ascending=False)
        top_sig_str = ", ".join(f"{col} (|Z|={val:.1f})" for col, val in row_z.head(3).items())

        severities.append(sev)
        patterns.append(pat_label)
        pat_evidences.append(f"Pattern: {pat_ev}")
        sup_evidences.append(f"Signals: {top_sig_str}")
        hypotheses.append(
            f"HYPOTHESIS ({pat_label}): Signal change in ({primary_col}) [{pat_ev}] "
            f"with correlated deviations across [{top_sig_str}]."
        )
        actions.append("HUMAN REVIEW REQUIRED: Verify telemetry bounds and subsystem state before intervention.")

    out_df["baseline_value"] = np.round(rolling_baseline, 4)
    out_df["Anomaly_Score"] = np.round(test_scores, 4)
    out_df["Predicted_Anomaly"] = pred_flags
    out_df["Severity"] = severities
    out_df["Anomaly_Pattern"] = patterns
    out_df["Pattern_Evidence"] = pat_evidences
    out_df["Supporting_Evidence"] = sup_evidences
    out_df["Hypothesis"] = hypotheses
    out_df["Triage_Action"] = actions

    out_df.attrs["multi_channel_summary"] = _compute_multi_channel_summary(
        train_df, out_df, feature_cols, pred_flags
    )
    return out_df


def evaluate_predictions(out_df: pd.DataFrame, anomaly_sequences: list) -> dict:
    if "ground_truth" not in out_df.columns or out_df["ground_truth"].isna().all():
        return {
            "precision": None,
            "recall": None,
            "f1": None,
            "fpr": None,
            "detected_sequences": None,
            "total_sequences": None,
            "mean_detection_delay": "N/A",
        }

    y_true = out_df["ground_truth"].fillna(0).astype(int).to_numpy()
    y_pred = out_df["Predicted_Anomaly"].fillna(0).astype(int).to_numpy()
    steps = out_df["timestep"].to_numpy() if "timestep" in out_df.columns else np.arange(len(out_df))

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = round((tp / (tp + fp)) * 100.0, 1) if (tp + fp) > 0 else 0.0
    recall = round((tp / (tp + fn)) * 100.0, 1) if (tp + fn) > 0 else 0.0
    f1 = round((2 * precision * recall) / (precision + recall), 1) if (precision + recall) > 0 else 0.0
    fpr = round((fp / (fp + tn)) * 100.0, 1) if (fp + tn) > 0 else 0.0

    caught = 0
    delays = []
    for start_step, end_step in anomaly_sequences:
        seq_mask = (steps >= start_step) & (steps <= end_step)
        caught_steps = steps[seq_mask & (y_pred == 1)]
        if len(caught_steps) > 0:
            caught += 1
            delays.append(int(caught_steps[0] - start_step))

    mean_delay = f"{round(float(np.mean(delays)), 1)} steps" if delays else "N/A"

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "detected_sequences": caught,
        "total_sequences": len(anomaly_sequences),
        "mean_detection_delay": mean_delay,
    }


def evaluate_benchmark_channels(
    channels: list[str],
    detector_type: str = "Isolation Forest (Unsupervised ML)",
    threshold_pct: float = 2.0,
) -> list[dict]:
    summary_rows = []
    for ch in channels:
        try:
            bundle = load_channel_data(ch)
            out_df = run_detectors(
                bundle["train_df"],
                bundle["test_df"],
                bundle["feature_cols"],
                detector_type=detector_type,
                threshold_pct=threshold_pct,
            )
            metrics = evaluate_predictions(out_df, bundle.get("anomaly_sequences", []))
            summary_rows.append({
                "channel": ch,
                "spacecraft": bundle["spacecraft"],
                "source_type": "synthetic_demo" if bundle.get("is_synthetic") else "public_benchmark",
                "is_synthetic": bool(bundle.get("is_synthetic", False)),
                "flagged_count": int(out_df["Predicted_Anomaly"].sum()),
                "metrics": metrics,
            })
        except Exception as exc:
            summary_rows.append({
                "channel": ch,
                "status": "error",
                "error": str(exc),
            })
    return summary_rows




def inject_degraded_condition(test_df: pd.DataFrame, condition: str = "nominal", value_col: str = "value") -> pd.DataFrame:
    """
    Inject realistic telemetry degradation into the test window BEFORE causal imputation.
    Supported: 'nominal', 'blackout_15', 'rf_noise', 'frozen_sensor'.
    """
    df = test_df.copy()
    n = len(df)
    if condition == "nominal" or n < 10 or value_col not in df.columns:
        return df

    vals = df[value_col].to_numpy(dtype=float)

    if condition == "blackout_15":
        # Create a contiguous 15% downlink blackout gap mid-window
        gap_len = max(3, int(n * 0.15))
        start = max(1, n // 3)
        end = min(n - 1, start + gap_len)
        vals[start:end] = np.nan
        df[value_col] = vals

    elif condition == "rf_noise":
        # Inject an RF noise burst across 20% of the test window
        rng = np.random.default_rng(42)
        burst_len = max(4, int(n * 0.20))
        start = max(1, n // 2 - burst_len // 2)
        end = min(n, start + burst_len)
        std = float(np.nanstd(vals)) or 1.0
        vals[start:end] = vals[start:end] + rng.normal(0, 1.5 * std, size=end - start)
        df[value_col] = vals

    elif condition == "frozen_sensor":
        # Repeat a stuck reading across 20% of the test window
        freeze_len = max(4, int(n * 0.20))
        start = max(1, n // 3)
        end = min(n, start + freeze_len)
        stuck_val = vals[start - 1]
        vals[start:end] = stuck_val
        df[value_col] = vals

    return df


def compute_signal_integrity(
    raw_test_df: pd.DataFrame,
    train_df: pd.DataFrame,
    value_col: str = "value",
    condition: str = "nominal",
) -> dict:
    """
    Compute data-integrity metrics on the test window (before causal imputation fills NaNs).
    """
    if value_col not in raw_test_df.columns or len(raw_test_df) == 0:
        return {
            "condition_applied": condition,
            "missing_pct": 0.0,
            "imputed_count": 0,
            "imputed_timesteps": [],
            "flatline_count": 0,
            "flatline_timesteps": [],
            "noise_floor_ratio": 1.0,
            "overall_status": "UNKNOWN",
        }

    test_vals = raw_test_df[value_col].to_numpy(dtype=float)
    train_vals = train_df[value_col].to_numpy(dtype=float) if value_col in train_df.columns else test_vals
    timesteps = (
        raw_test_df["timestep"].to_numpy()
        if "timestep" in raw_test_df.columns
        else np.arange(len(test_vals))
    )

    # 1. Missing / imputed points
    nan_mask = np.isnan(test_vals)
    imputed_timesteps = [int(t) for t in timesteps[nan_mask]]
    missing_pct = round(float(nan_mask.mean() * 100.0), 2)

    # 2. Flatline / frozen sensor detection (3+ consecutive identical valid readings)
    flatline_timesteps = []
    run_len = 1
    for i in range(1, len(test_vals)):
        if (
            not np.isnan(test_vals[i])
            and not np.isnan(test_vals[i - 1])
            and np.isclose(test_vals[i], test_vals[i - 1], atol=1e-9)
        ):
            run_len += 1
            if run_len == 3:
                flatline_timesteps.extend([int(timesteps[i - 2]), int(timesteps[i - 1]), int(timesteps[i])])
            elif run_len > 3:
                flatline_timesteps.append(int(timesteps[i]))
        else:
            run_len = 1
    flatline_timesteps = sorted(set(flatline_timesteps))

    # 3. High-frequency noise floor ratio (test diff std vs. train diff std)
    test_diff = np.diff(test_vals[~nan_mask]) if np.sum(~nan_mask) > 2 else np.array([0.0])
    train_valid = train_vals[~np.isnan(train_vals)]
    train_diff = np.diff(train_valid) if len(train_valid) > 2 else np.array([1.0])
    test_vol = float(np.std(test_diff)) if len(test_diff) > 0 else 0.0
    train_vol = float(np.std(train_diff)) if len(train_diff) > 0 else 1.0
    noise_ratio = round(test_vol / max(train_vol, 1e-6), 2)

    # Overall status tag
    if missing_pct >= 5.0:
        status = "DEGRADED · DROPOUTS"
    elif len(flatline_timesteps) >= 3:
        status = "DEGRADED · FLATLINE"
    elif noise_ratio >= 2.0:
        status = "DEGRADED · HIGH NOISE"
    else:
        status = "CLEAN SIGNAL"

    return {
        "condition_applied": condition,
        "missing_pct": missing_pct,
        "imputed_count": len(imputed_timesteps),
        "imputed_timesteps": imputed_timesteps,
        "flatline_count": len(flatline_timesteps),
        "flatline_timesteps": flatline_timesteps,
        "noise_floor_ratio": noise_ratio,
        "overall_status": status,
    }


