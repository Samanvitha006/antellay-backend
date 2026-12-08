import io
import json
import os
import shutil
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from main import app
from telemanom_engine import load_channel_data

client = TestClient(app)


def _make_csv_bytes(rows: int, include_gt: bool = True, include_battery: bool = True) -> bytes:
    rng = np.random.default_rng(7)
    steps = np.arange(rows)
    data = {
        "timestep": steps,
        "value": np.sin(steps / 10.0) + rng.normal(0, 0.1, rows),
        "temperature_c": 22.0 + rng.normal(0, 0.2, rows),
    }
    if include_battery:
        data["battery_pct"] = np.linspace(75.0, 48.0, rows)
    if include_gt:
        gt = np.zeros(rows, dtype=int)
        if rows >= 25:
            gt[-6:] = 1
            data["value"][-6:] += 5.0
        data["ground_truth"] = gt
    df = pd.DataFrame(data)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def test_health_and_channels():
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    r_ch = client.get("/channels")
    assert r_ch.status_code == 200
    assert "P-1" in r_ch.json()["channels"]


def test_cached_synthetic_provenance_persists_on_second_run(monkeypatch):
    chan_id = "TEST-SYN-99"
    train_p = f"data/train/{chan_id}.parquet"
    test_p = f"data/test/{chan_id}.parquet"
    prov_p = f"data/provenance_{chan_id}.json"

    for p in (train_p, test_p, prov_p):
        if os.path.exists(p):
            os.remove(p)

    def fail_download(*args, **kwargs):
        raise RuntimeError("Simulated offline failure")

    monkeypatch.setattr("urllib.request.urlretrieve", fail_download)

    try:
        # First run: download fails -> generates synthetic files + provenance manifest
        first = load_channel_data(chan_id)
        assert first["is_synthetic"] is True
        assert first["source_type"] == "synthetic_demo"
        assert os.path.exists(prov_p)

        # Second run: reads cached parquet from disk -> MUST still report is_synthetic=True
        second = load_channel_data(chan_id)
        assert second["is_synthetic"] is True
        assert second["source_type"] == "synthetic_demo"
    finally:
        for p in (train_p, test_p, prov_p):
            if os.path.exists(p):
                os.remove(p)


@pytest.mark.parametrize("row_count", [0, 5, 20, 29])
def test_small_or_empty_uploads_rejected_with_400(row_count):
    csv_bytes = b"timestep,value\n" if row_count == 0 else _make_csv_bytes(row_count)
    res = client.post(
        "/upload-telemetry",
        files={"file": (f"small_{row_count}.csv", csv_bytes, "text/csv")},
    )
    assert res.status_code == 400


def test_valid_labeled_and_unlabeled_uploads():
    # Labeled 60-row upload
    labeled_bytes = _make_csv_bytes(60, include_gt=True, include_battery=True)
    res_labeled = client.post(
        "/upload-telemetry",
        files={"file": ("labeled_60.csv", labeled_bytes, "text/csv")},
    )
    assert res_labeled.status_code == 200
    body = res_labeled.json()
    assert body["data_source"]["is_live"] is False
    assert body["metrics"]["f1"] is not None
    assert body["predictive_health"]["available"] is True
    assert body["root_cause"]["is_hypothesis"] is True

    # Unlabeled 60-row upload -> supervised metrics must be None / N/A
    unlabeled_bytes = _make_csv_bytes(60, include_gt=False, include_battery=False)
    res_unlabeled = client.post(
        "/upload-telemetry",
        files={"file": ("unlabeled_60.csv", unlabeled_bytes, "text/csv")},
    )
    assert res_unlabeled.status_code == 200
    u_body = res_unlabeled.json()
    assert u_body["metrics"]["f1"] is None
    assert u_body["metrics"]["mean_detection_delay"] == "N/A"
    assert u_body["predictive_health"]["available"] is False


def test_simulated_health_demo_endpoint():
    res = client.get("/simulated-health-demo")
    assert res.status_code == 200
    body = res.json()
    assert body["data_source"]["type"] == "simulated_demo"
    assert body["data_source"]["is_live"] is False
    assert body["data_source"]["is_simulated"] is True
    assert body["predictive_health"]["available"] is True
    assert body["predictive_health"]["is_simulated"] is True
