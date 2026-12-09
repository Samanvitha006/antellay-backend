import ast
import json
import os
import urllib.request
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import RobustScaler

LABELS_URL = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"

BENCHMARK_CHANNELS = [
    "P-1", "S-1", "E-1", "E-2", "E-3", "T-1", "T-2", "G-1", "D-1", "A-1", "M-1", "F-1"
]

SUBSYSTEM_KEYWORD_MAP: dict[str, list[str]] = {
    "Power / Battery Subsystem": ["battery", "soc", "state_of_charge", "voltage", "volt", "current", "amp", "power", "watt", "solar"],
    "Thermal Control Subsystem": ["temp", "temperature", "thermal", "heat", "heater", "radiator", "cool"],
    "Communications Subsystem": ["signal", "rssi", "snr", "comm", "rf", "downlink", "uplink", "antenna", "bit_error"],
    "Attitude & Propulsion Subsystem": ["attitude", "gyro", "wheel", "reaction", "thruster", "prop", "pitch", "roll", "yaw", "torque"],
}


def load_labels_metadata() -> pd.DataFrame:
    return pd.read_csv(LABELS_URL)


def validate_and_clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if df is None or df.empty:
        raise ValueError("Dataset is empty.")
    df = df.copy()
    if "timestep" not in df.columns:
        df["timestep"] = np.arange(len(df))
    df = df.sort_values("timestep").drop_duplicates(subset=["timestep"]).reset_index(drop=True)
    feature_cols = [c for c in df.columns if c not in ["timestep", "ground_truth", "sequence_id"]]
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
    return df, feature_cols


def _provenance_path(chan_id: str) -> str:
    return f"data/provenance_{chan_id}.json"


def _read_provenance(chan_id: str) -> dict | None:
    path = _provenance_path(chan_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "is_synthetic" in data:
            return data
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _write_provenance(chan_id: str, payload: dict) -> None:
    os.makedirs("data", exist_ok=True)
    with open(_provenance_path(chan_id), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _generate_synthetic_channel(chan_id: str, train_path: str, test_path: str) -> dict:
    seed = sum(ord(ch) for ch in chan_id) + 42
    rng = np.random.default_rng(seed)
    timesteps = np.arange(1500)

    train_data = pd.DataFrame({
        "timestep": timesteps[:1000],
        "value": np.sin(timesteps[:1000] / 20.0) + rng.normal(0.0, 0.1, 1000),
    })
    test_data = pd.DataFrame({
        "timestep": timesteps[1000:],
        "value": np.sin(timesteps[1000:] / 20.0) + rng.normal(0.0, 0.1, 500),
    })
    test_data.loc[200:230, "value"] += 5.5
    for i in range(5):
        train_data[f"cmd_{i}"] = 0
        test_data[f"cmd_{i}"] = 0

    train_data.to_parquet(train_path, index=False)
    test_data.to_parquet(test_path, index=False)

    manifest = {
        "chan_id": chan_id,
        "source_type": "synthetic_demo",
        "is_synthetic": True,
        "spacecraft": "Synthetic Fallback",
        "anomaly_sequences": [[1200, 1230]],
        "anomaly_classes": ["synthetic_spike"],
    }
    _write_provenance(chan_id, manifest)
    return manifest


def load_channel_data(chan_id: str) -> dict:
    os.makedirs("data/train", exist_ok=True)
    os.makedirs("data/test", exist_ok=True)

    train_path = f"data/train/{chan_id}.parquet"
    test_path = f"data/test/{chan_id}.parquet"

    train_url = f"https://huggingface.co/datasets/appleparan/telemanom/raw/main/train/{chan_id}.parquet"
    test_url = f"https://huggingface.co/datasets/appleparan/telemanom/raw/main/test/{chan_id}.parquet"

    files_exist = os.path.exists(train_path) and os.path.exists(test_path)
    manifest = _read_provenance(chan_id) if files_exist else None

    if not files_exist:
        try:
            urllib.request.urlretrieve(train_url, train_path)
            urllib.request.urlretrieve(test_url, test_path)
            manifest = {
                "chan_id": chan_id,
                "source_type": "public_benchmark",
                "is_synthetic": False,
                "spacecraft": "Unknown",
                "anomaly_sequences": [],
                "anomaly_classes": [],
            }
            _write_provenance(chan_id, manifest)
        except Exception:
            manifest = _generate_synthetic_channel(chan_id, train_path, test_path)
    elif manifest is None:
        manifest = {
            "chan_id": chan_id,
            "source_type": "synthetic_demo",
            "is_synthetic": True,
            "spacecraft": "Synthetic Fallback",
            "anomaly_sequences": [[1200, 1230]],
            "anomaly_classes": ["synthetic_cached"],
        }
        _write_provenance(chan_id, manifest)

    is_synthetic = bool(manifest.get("is_synthetic", True))
    train_raw = pd.read_parquet(train_path)
    test_raw = pd.read_parquet(test_path)

    train_df, feature_cols = validate_and_clean_dataframe(train_raw)
    test_df, _ = validate_and_clean_dataframe(test_raw)

    spacecraft = str(manifest.get("spacecraft", "Synthetic Fallback" if is_synthetic else "Unknown"))
    anomaly_sequences = list(manifest.get("anomaly_sequences", []))
    anomaly_classes = list(manifest.get("anomaly_classes", []))

    if not is_synthetic:
        try:
            labels_df = load_labels_metadata()
            chan_meta = labels_df[labels_df["chan_id"] == chan_id]
            if not chan_meta.empty:
                row = chan_meta.iloc[0]
                spacecraft = str(row["spacecraft"])
                try:
                    val_seq = row["anomaly_sequences"]
                    anomaly_sequences = ast.literal_eval(str(val_seq)) if pd.notna(val_seq) else []
                except (ValueError, SyntaxError):
                    anomaly_sequences = []
                if "class" in row and pd.notna(row["class"]):
                    try:
                        anomaly_classes = ast.literal_eval(str(row["class"]))
                    except (ValueError, SyntaxError):
                        anomaly_classes = []
        except Exception:
            pass

    test_df["ground_truth"] = 0
    test_df["sequence_id"] = -1

    valid_sequences = []
    test_min, test_max = int(test_df["timestep"].min()), int(test_df["timestep"].max())
    for idx, seq in enumerate(anomaly_sequences):
        start_step, end_step = int(seq[0]), int(seq[1])
        if end_step >= test_min and start_step <= test_max:
            valid_sequences.append([start_step, end_step])
            mask = (test_df["timestep"] >= start_step) & (test_df["timestep"] <= end_step)
            test_df.loc[mask, "ground_truth"] = 1
            test_df.loc[mask, "sequence_id"] = idx

    return {
        "chan_id": chan_id,
        "spacecraft": spacecraft,
        "source_type": "synthetic_demo" if is_synthetic else "public_benchmark",
        "is_synthetic": is_synthetic,
        "train_df": train_df,
        "test_df": test_df,
        "feature_cols": feature_cols,
        "anomaly_sequences": valid_sequences,
        "anomaly_classes": anomaly_classes,
    }


def generate_simulated_health_telemetry(num_rows: int = 120) -> pd.DataFrame:
    """Clearly labeled simulated spacecraft telemetry with battery/SoC, bus voltage, and temperature."""
    rng = np.random.default_rng(108)
    steps = np.arange(num_rows)
    base_soc = np.linspace(78.0, 52.0, num_rows) + rng.normal(0.0, 0.25, num_rows)
    bus_voltage = 28.4 - (78.0 - base_soc) * 0.09 + rng.normal(0.0, 0.08, num_rows)
    temp_c = 22.0 + np.sin(steps / 14.0) * 2.0 + rng.normal(0.0, 0.3, num_rows)
    ground_truth = np.zeros(num_rows, dtype=int)

    # Inject sustained discharge + thermal excursion window near the tail
    start_idx = max(10, num_rows - 22)
    base_soc[start_idx:] -= np.linspace(1.5, 9.5, num_rows - start_idx)
    bus_voltage[start_idx:] -= np.linspace(0.6, 2.4, num_rows - start_idx)
    temp_c[start_idx:] += np.linspace(2.5, 7.8, num_rows - start_idx)
    ground_truth[start_idx:] = 1

    return pd.DataFrame({
        "timestep": steps,
        "value": np.round(base_soc, 3),
        "battery_pct": np.round(np.clip(base_soc, 5.0, 100.0), 3),
        "bus_voltage_v": np.round(bus_voltage, 3),
        "temperature_c": np.round(temp_c, 3),
        "ground_truth": ground_truth,
    })


def classify_anomaly_pattern(series: pd.Series, idx: int, window: int = 8) -> tuple[str, str]:
    """Prototype pattern classifier: sudden spike, gradual drift, sustained shift, or unusual variance."""
    vals = series.to_numpy(dtype=float)
    if len(vals) < 4:
        return "Prototype Unclassified", "Series too short for multi-step pattern analysis."

    start = max(0, idx - window)
    prev_start = max(0, start - window)
    win_slice = vals[start : idx + 1]
    prev_slice = vals[prev_start:start] if start > prev_start else vals[: max(1, idx)]

    curr_val = float(vals[idx])
    prev_val = float(vals[idx - 1]) if idx > 0 else curr_val
    step_jump = abs(curr_val - prev_val)
    win_std = float(np.std(win_slice)) if len(win_slice) > 1 else 0.0
    prev_std = float(np.std(prev_slice)) + 1e-6 if len(prev_slice) > 1 else 1e-6
    var_ratio = win_std / prev_std

    if len(win_slice) >= 3:
        x = np.arange(len(win_slice), dtype=float)
        slope = float(np.polyfit(x, win_slice, 1)[0])
    else:
        slope = 0.0

    win_mean_diff = abs(float(np.mean(win_slice)) - float(np.mean(prev_slice)))

    if var_ratio >= 2.2 and step_jump < max(3.0 * prev_std, 1e-3):
        return (
            "Unusual Variance",
            f"Rolling window std/baseline std ratio = {var_ratio:.2f}x over last {len(win_slice)} steps.",
        )
    if step_jump >= max(2.5 * win_std, 1.5 * win_mean_diff, 1e-3) and abs(slope) < abs(step_jump) * 0.4:
        return (
            "Sudden Spike",
            f"Step-to-step delta = {step_jump:.3f} at index {idx} relative to local window std {win_std:.3f}.",
        )
    if abs(slope) >= 0.15 and win_mean_diff >= 0.35:
        direction = "upward" if slope > 0 else "downward"
        return (
            "Gradual Drift",
            f"Consistent {direction} trend (slope={slope:.3f}/step, window shift={win_mean_diff:.3f}).",
        )
    return (
        "Sustained Shift",
        f"Elevated/shifted local mean delta = {win_mean_diff:.3f} across recent window (slope={slope:.3f}/step).",
    )


def build_multi_channel_summary(test_df: pd.DataFrame, z_matrix: pd.DataFrame, anomaly_mask: pd.Series) -> dict:
    """Computes channel contribution shares and pairwise correlation/co-occurrence evidence."""
    cols = list(z_matrix.columns)
    anom_z = z_matrix[anomaly_mask] if anomaly_mask.any() else z_matrix

    mean_z = anom_z.mean(axis=0)
    total_z = float(mean_z.sum()) + 1e-6
    contributions = []
    for col in mean_z.sort_values(ascending=False).index:
        share_pct = round(float(mean_z[col] / total_z) * 100.0, 1)
        contributions.append({
            "channel": col,
            "mean_abs_z": round(float(mean_z[col]), 2),
            "contribution_pct": share_pct,
        })

    co_occurring_pairs = []
    if len(cols) >= 2:
        corr = test_df[cols].corr().fillna(0.0)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                r_val = float(corr.iloc[i, j])
                if abs(r_val) >= 0.5:
                    co_occurring_pairs.append({
                        "channels": [cols[i], cols[j]],
                        "correlation": round(r_val, 3),
                    })
        co_occurring_pairs.sort(key=lambda item: abs(item["correlation"]), reverse=True)

    is_multi_channel = len(cols) > 1
    note = (
        "Multi-channel contribution and correlation computed across telemetry columns (prototype statistical evidence)."
        if is_multi_channel
        else "Single primary telemetry channel present; multi-channel cross-correlation not applicable."
    )
    return {
        "is_multi_channel": is_multi_channel,
        "channel_count": len(cols),
        "top_contributors": contributions[:5],
        "correlated_pairs": co_occurring_pairs[:5],
        "caveat": note,
    }


def _preprocess_train_test_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    primary_col: str,
    rolling_window: int,
) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(train_df[feature_cols])
    X_test_scaled = scaler.transform(test_df[feature_cols])

    test_baseline = (
        test_df[primary_col]
        .rolling(window=rolling_window, min_periods=1)
        .median()
    )
    return X_train_scaled, X_test_scaled, test_baseline


def run_detectors(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    detector_type: str = "Isolation Forest (Unsupervised ML)",
    threshold_pct: float = 3.0,
    rolling_window: int = 30,
) -> pd.DataFrame:
    train_clean = train_df.reset_index(drop=True).copy()
    test_out = test_df.reset_index(drop=True).copy()
    primary_col = "value" if "value" in feature_cols else feature_cols[0]

    X_train, X_test, baseline_series = _preprocess_train_test_features(
        train_clean, test_out, feature_cols, primary_col, rolling_window
    )
    test_out["baseline_value"] = baseline_series.values

    if detector_type == "Rolling Robust Baseline (Statistical)":
        train_rolling_med = train_clean[primary_col].rolling(window=rolling_window, min_periods=1).median()
        train_resid = np.abs(train_clean[primary_col] - train_rolling_med)
        mad = float(np.median(train_resid)) + 1e-6

        cal_scores = (train_resid / mad).to_numpy(dtype=float)
        dynamic_threshold = float(np.percentile(cal_scores, 100.0 - threshold_pct))

        test_resid = np.abs(test_out[primary_col] - test_out["baseline_value"])
        test_scores = (test_resid / mad).to_numpy(dtype=float)

        test_out["Anomaly_Score"] = np.round(test_scores, 4)
        test_out["Predicted_Anomaly"] = (test_scores > dynamic_threshold).astype(int)
        test_out["Threshold_Used"] = round(dynamic_threshold, 4)
    else:
        split_idx = max(5, int(len(X_train) * 0.85))
        X_fit, X_val = X_train[:split_idx], X_train[split_idx:]
        if len(X_val) == 0:
            X_val = X_fit

        contamination_rate = max(0.01, min(0.25, threshold_pct / 100.0))
        model = IsolationForest(
            n_estimators=200,
            random_state=42,
            contamination=contamination_rate,
        )
        model.fit(X_fit)

        val_raw_scores = model.decision_function(X_val)
        dynamic_threshold = float(np.percentile(val_raw_scores, threshold_pct))
        cal_scores = (-val_raw_scores).astype(float)

        test_raw_scores = model.decision_function(X_test)
        test_out["Anomaly_Score"] = np.round(-test_raw_scores, 4)
        test_out["Predicted_Anomaly"] = (test_raw_scores < dynamic_threshold).astype(int)
        test_out["Threshold_Used"] = round(-dynamic_threshold, 4)

    # Causal trailing smoothing (no future look-ahead)
    test_out["Predicted_Anomaly"] = (
        test_out["Predicted_Anomaly"]
        .rolling(window=3, min_periods=1, center=False)
        .max()
        .fillna(0)
        .astype(int)
    )

    high_thresh = float(np.percentile(cal_scores, 99.5))
    med_thresh = float(np.percentile(cal_scores, 98.0))

    def assign_severity(row):
        if row["Predicted_Anomaly"] == 0:
            return "Nominal"
        if row["Anomaly_Score"] >= high_thresh:
            return "High"
        if row["Anomaly_Score"] >= med_thresh:
            return "Medium"
        return "Low"

    test_out["Severity"] = test_out.apply(assign_severity, axis=1)

    train_means = train_clean[feature_cols].mean()
    train_stds = train_clean[feature_cols].std().replace(0, 1e-6)
    z_matrix = ((test_out[feature_cols] - train_means) / train_stds).abs()

    test_out["Primary_Z_Score"] = np.round(z_matrix[primary_col], 2)
    test_out["Top_Correlated_Feature"] = z_matrix.idxmax(axis=1)

    patterns, pattern_evidences = [], []
    hypotheses, evidences, actions = [], [], []

    for i in test_out.index:
        if test_out.loc[i, "Predicted_Anomaly"] == 0:
            patterns.append("Nominal")
            pattern_evidences.append("Within calibrated nominal envelope.")
            hypotheses.append("Nominal baseline behavior.")
            evidences.append("None")
            actions.append("No operational action required.")
            continue

        pat_label, pat_ev = classify_anomaly_pattern(test_out[primary_col], i)
        patterns.append(pat_label)
        pattern_evidences.append(pat_ev)

        row_z = z_matrix.loc[i]
        elevated = row_z[row_z > 1.5].sort_values(ascending=False)
        top_signals = [f"{col} (|Z|={val:.1f})" for col, val in elevated.head(3).items()]
        evidence_str = ", ".join(top_signals) if top_signals else f"{primary_col} deviation"

        hyp_str = (
            f"HYPOTHESIS ({pat_label}): Signal change in ({primary_col}) [{pat_ev}] "
            f"with correlated deviations across [{evidence_str}]."
        )
        triage_note = "HUMAN REVIEW REQUIRED: Verify telemetry bounds against mission flight rules before operational intervention."
        hypotheses.append(hyp_str)
        evidences.append(evidence_str)
        actions.append(triage_note)

    test_out["Anomaly_Pattern"] = patterns
    test_out["Pattern_Evidence"] = pattern_evidences
    test_out["Hypothesis"] = hypotheses
    test_out["Supporting_Evidence"] = evidences
    test_out["Triage_Action"] = actions
    test_out.attrs["multi_channel_summary"] = build_multi_channel_summary(
        test_out, z_matrix, test_out["Predicted_Anomaly"] == 1
    )

    return test_out


def evaluate_predictions(test_df: pd.DataFrame, anomaly_sequences: list) -> dict:
    if "ground_truth" not in test_df.columns:
        return {
            "precision": None,
            "recall": None,
            "f1": None,
            "fpr": None,
            "tp": None,
            "fp": None,
            "tn": None,
            "fn": None,
            "total_sequences": None,
            "detected_sequences": None,
            "mean_detection_delay": "N/A",
        }

    y_true = test_df["ground_truth"].fillna(0).astype(int).values
    y_pred = test_df["Predicted_Anomaly"].fillna(0).astype(int).values

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    delays = []
    detected_sequences = 0
    for seq in anomaly_sequences:
        start_step, end_step = int(seq[0]), int(seq[1])
        seq_slice = test_df[(test_df["timestep"] >= start_step) & (test_df["timestep"] <= end_step)]
        detected_rows = seq_slice[seq_slice["Predicted_Anomaly"] == 1]
        if not detected_rows.empty:
            detected_sequences += 1
            first_detected_step = int(detected_rows["timestep"].iloc[0])
            delays.append(first_detected_step - start_step)

    mean_delay = float(np.mean(delays)) if delays else None

    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "fpr": round(float(fpr), 4),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "total_sequences": len(anomaly_sequences),
        "detected_sequences": detected_sequences,
        "mean_detection_delay": round(mean_delay, 1) if mean_delay is not None else "N/A",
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
            train_df = bundle["train_df"]
            test_df = bundle["test_df"]
            sequences = bundle.get("anomaly_sequences", [])
            feature_cols = [c for c in ["value"] if c in test_df.columns]
            if not feature_cols:
                feature_cols = [
                    c for c in test_df.select_dtypes(include="number").columns
                    if c not in {"timestep", "ground_truth"}
                ]
            out_df = run_detectors(
                train_df,
                test_df,
                feature_cols,
                detector_type=detector_type,
                threshold_pct=threshold_pct,
            )
            has_gt = "ground_truth" in test_df.columns and test_df["ground_truth"].notna().any()
            if has_gt:
                eval_df = out_df.copy()
                eval_df["ground_truth"] = test_df["ground_truth"].fillna(0).astype(int).values
                metrics = evaluate_predictions(eval_df, sequences)
            else:
                metrics = {
                    "precision": None,
                    "recall": None,
                    "f1": None,
                    "false_positive_rate": None,
                    "sequences_caught": 0,
                    "total_sequences": len(sequences),
                    "mean_detection_delay": "N/A",
                }
            summary_rows.append({
                "channel": ch,
                "source_type": bundle.get("source_type", "nasa_benchmark"),
                "is_synthetic": bool(bundle.get("is_synthetic", False)),
                "flagged_count": int(out_df["Predicted_Anomaly"].sum()),
                "has_ground_truth": bool(has_gt),
                "metrics": metrics,
            })
        except Exception as exc:
            summary_rows.append({
                "channel": ch,
                "status": "error",
                "error": str(exc),
            })
    return summary_rows
