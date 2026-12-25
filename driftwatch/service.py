"""FastAPI service: predict, log, monitor.

Endpoints
  POST /predict   one encounter's features -> readmission probability + decision
  GET  /drift     current monitor state and the last window's detector statistics
  GET  /metrics   Prometheus text format (request count, latency, drift alarms)
  GET  /health    liveness plus the model version and feature list

The monitor runs inside the request path: every prediction appends its features
to the current window. That is deliberate, because it measures the cost of
monitoring in the same number that matters for serving.
"""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Response
from pydantic import BaseModel, Field

from .monitor import MonitorConfig, WindowMonitor

ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "model.pkl"


class Encounter(BaseModel):
    """One hospital encounter. Field names match the training columns."""
    time_in_hospital: float = Field(..., ge=0, le=30)
    num_lab_procedures: float = Field(..., ge=0)
    num_procedures: float = Field(..., ge=0)
    num_medications: float = Field(..., ge=0)
    number_outpatient: float = Field(..., ge=0)
    number_emergency: float = Field(..., ge=0)
    number_inpatient: float = Field(..., ge=0)
    number_diagnoses: float = Field(..., ge=0)
    age: str
    gender: str
    race: str
    admission_type_id: str
    discharge_disposition_id: str
    insulin: str
    A1Cresult: str


def load_artifact(path: Path = ARTIFACT) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def build_state(artifact: dict, config: MonitorConfig | None = None) -> dict:
    if os.environ.get("DRIFTWATCH_NO_MONITOR") == "1":
        # Serving-only mode, used by the load test to isolate the cost of monitoring.
        return {"artifact": artifact, "monitor": None, "model": artifact["model"],
                "threshold": artifact["threshold"], "started_at": time.time(),
                "n_requests": 0, "latencies": [], "n_alarms": 0}
    monitor = WindowMonitor(
        reference=artifact["reference"],
        numeric_features=artifact["numeric_features"],
        categorical_features=artifact["categorical_features"],
        config=config or MonitorConfig(window_size=200, consecutive=1),
    )
    return {
        "artifact": artifact,
        "monitor": monitor,
        "model": artifact["model"],
        "threshold": artifact["threshold"],
        "started_at": time.time(),
        "n_requests": 0,
        "latencies": [],
        "n_alarms": 0,
    }


app = FastAPI(title="driftwatch", version="1.0")
STATE = build_state(load_artifact())


class Prediction(BaseModel):
    probability: float
    decision: int
    model_version: str


@app.get("/health")
def health() -> dict:
    art = STATE["artifact"]
    return {"status": "ok", "model_version": art["version"],
            "numeric_features": art["numeric_features"],
            "categorical_features": art["categorical_features"],
            "uptime_seconds": round(time.time() - STATE["started_at"], 1)}


@app.post("/predict", response_model=Prediction)
def predict(encounter: Encounter) -> Prediction:
    t0 = time.perf_counter()
    row = encounter.model_dump()
    frame = STATE["artifact"]["feature_frame"](row)
    prob = float(STATE["model"].predict_proba(frame)[0, 1])
    decision = int(prob >= STATE["threshold"])
    events = STATE["monitor"].observe(row) if STATE["monitor"] else []
    STATE["n_requests"] += 1
    STATE["latencies"].append(time.perf_counter() - t0)
    if events:
        STATE["n_alarms"] += len(events)
    return Prediction(probability=prob, decision=decision,
                      model_version=STATE["artifact"]["version"])


@app.get("/drift")
def drift() -> dict:
    if STATE["monitor"] is None:
        return {"monitoring": "disabled"}
    return STATE["monitor"].summary()


@app.get("/metrics")
def metrics() -> Response:
    lat = STATE["latencies"][-1000:]
    p50 = float(np.percentile(lat, 50) * 1000) if lat else 0.0
    p95 = float(np.percentile(lat, 95) * 1000) if lat else 0.0
    lines = [
        "# HELP driftwatch_requests_total Total prediction requests served.",
        "# TYPE driftwatch_requests_total counter",
        f"driftwatch_requests_total {STATE['n_requests']}",
        "# HELP driftwatch_drift_alarms_total Drift alarms raised.",
        "# TYPE driftwatch_drift_alarms_total counter",
        f"driftwatch_drift_alarms_total {STATE['n_alarms']}",
        "# HELP driftwatch_windows_evaluated_total Monitoring windows evaluated.",
        "# TYPE driftwatch_windows_evaluated_total counter",
        f"driftwatch_windows_evaluated_total "
        f"{STATE['monitor'].window_index if STATE['monitor'] else 0}",
        "# HELP driftwatch_request_latency_ms Request latency in milliseconds.",
        "# TYPE driftwatch_request_latency_ms gauge",
        f'driftwatch_request_latency_ms{{quantile="0.5"}} {p50:.3f}',
        f'driftwatch_request_latency_ms{{quantile="0.95"}} {p95:.3f}',
    ]
    for r in (STATE["monitor"].last_results if STATE["monitor"] else []):
        if r.detector == "psi":
            lines.append(f'driftwatch_psi{{feature="{r.feature}"}} {r.statistic:.4f}')
    return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")


@app.get("/")
def root() -> dict:
    return {"service": "driftwatch", "docs": "/docs",
            "endpoints": ["/predict", "/drift", "/metrics", "/health"]}


def main() -> None:
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8077, log_level="warning")


if __name__ == "__main__":
    main()
