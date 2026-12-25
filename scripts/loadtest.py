"""HTTP load test for the service.

Runs `--threads` concurrent clients for `--requests` total requests each, and
reports throughput plus p50/p95/p99 latency and error count.

Run it twice against the same build: once with monitoring enabled and once with
DRIFTWATCH_NO_MONITOR=1, so the overhead of monitoring is a measured number
rather than a guess. On a single vCPU the interesting question is not peak
throughput but how much of the request budget monitoring consumes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SAMPLE = {
    "time_in_hospital": 4.0, "num_lab_procedures": 44.0, "num_procedures": 1.0,
    "num_medications": 14.0, "number_outpatient": 0.0, "number_emergency": 0.0,
    "number_inpatient": 1.0, "number_diagnoses": 8.0,
    "age": "[60-70)", "gender": "Female", "race": "Caucasian",
    "admission_type_id": "1", "discharge_disposition_id": "1",
    "insulin": "Steady", "A1Cresult": "None",
}


def worker(url: str, n: int, latencies: list, errors: list) -> None:
    with httpx.Client(timeout=10.0) as client:
        for _ in range(n):
            t0 = time.perf_counter()
            try:
                r = client.post(url, json=SAMPLE)
                r.raise_for_status()
                latencies.append((time.perf_counter() - t0) * 1000)
            except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
                errors.append(repr(exc))


def run(url: str, threads: int, requests_per_thread: int) -> dict:
    latencies: list[float] = []
    errors: list[str] = []
    total = threads * requests_per_thread
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(worker, url, requests_per_thread, latencies, errors)
                   for _ in range(threads)]
        for f in futures:
            f.result()
    wall = time.perf_counter() - t0
    lat = np.array(latencies) if latencies else np.array([0.0])
    return {
        "threads": threads,
        "total_requests": total,
        "ok_requests": len(latencies),
        "errors": len(errors),
        "wall_seconds": round(wall, 2),
        "throughput_rps": round(len(latencies) / wall, 1),
        "latency_ms_mean": round(float(lat.mean()), 2),
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 2),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
        "latency_ms_p99": round(float(np.percentile(lat, 99)), 2),
        "latency_ms_max": round(float(lat.max()), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8077/predict")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--requests-per-thread", type=int, default=150)
    ap.add_argument("--label", default="monitoring_on")
    ap.add_argument("--out", default="results/loadtest.json")
    args = ap.parse_args()

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {"label": args.label, **run(args.url, args.threads, args.requests_per_thread)}
    existing = []
    if out_path.exists():
        existing = json.loads(out_path.read_text())
        if isinstance(existing, dict):
            existing = [existing]
    existing.append(result)
    out_path.write_text(json.dumps(existing, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
