"""How fast does each detector notice, and how often does it cry wolf?

This is the experiment the whole project exists for. It replays real encounters
as a request stream, injects a case-mix change at a known point, and measures:

  detection latency   requests served after the change until the first alarm
  detection rate      share of runs that alarm within the observation window
  false alarm rate    alarms per 1,000 requests on a stream that never drifts

The drift is a mixture: after the onset, each request is drawn from a shifted
subpopulation (patients with a prior inpatient stay) with probability `severity`,
otherwise from the stationary pool. severity=0 is the no-drift control.

Everything here is offline and label-free, exactly like production monitoring.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from driftwatch.monitor import MonitorConfig, WindowMonitor  # noqa: E402

PRE_REQUESTS = 2400
POST_REQUESTS = 6400


def load_stream(data_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (stationary pool, shifted pool).

    The stationary pool is the whole population the model was trained on, so a
    severity of 0 reproduces the reference distribution by construction and any
    alarm there is a genuine false alarm.

    The shifted pool is encounters from patients with at least one prior
    inpatient visit: a real, coherent subpopulation, not a synthetic
    perturbation of one column. Shifting the mix of encounters is what actually
    happens to a hospital model when referral patterns change.
    """
    df = pd.read_csv(data_path, na_values="?", low_memory=False)
    df = df[~df["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])].copy()
    df = df.sample(frac=1.0, random_state=0)
    shifted = df[df["number_inpatient"] >= 1]
    return df.reset_index(drop=True), shifted.reset_index(drop=True)


def make_stream(stationary: pd.DataFrame, shifted: pd.DataFrame, severity: float,
                rng: np.random.Generator) -> list[dict]:
    rows = []
    for i in range(PRE_REQUESTS):
        rows.append(stationary.iloc[int(rng.integers(len(stationary)))].to_dict())
    for i in range(POST_REQUESTS):
        pool = shifted if rng.random() < severity else stationary
        rows.append(pool.iloc[int(rng.integers(len(pool)))].to_dict())
    return rows


def run_config(artifact: dict, rows: list[dict], detector: str, threshold: float,
               window_size: int, consecutive: int) -> dict:
    cfg = MonitorConfig(window_size=window_size, consecutive=consecutive,
                        thresholds={**MonitorConfig().thresholds, detector: threshold},
                        detectors=(detector,))
    monitor = WindowMonitor(artifact["reference"], artifact["numeric_features"],
                            artifact["categorical_features"], cfg)
    first_alarm_at = None
    n_alarms = 0
    for i, row in enumerate(rows, start=1):
        events = monitor.observe(row)
        if events:
            n_alarms += len(events)
            if first_alarm_at is None:
                first_alarm_at = i
    latency = None if first_alarm_at is None else first_alarm_at - PRE_REQUESTS
    return {"first_alarm_at": first_alarm_at, "latency_requests": latency,
            "n_alarms": n_alarms, "windows": monitor.window_index}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/diabetic_data.csv")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--window", type=int, default=400)
    ap.add_argument("--out", default="results/detection.json")
    args = ap.parse_args()

    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "artifacts" / "model.pkl", "rb") as fh:
        artifact = pickle.load(fh)
    stationary, shifted = load_stream(ROOT / args.data)
    print(f"stationary pool {len(stationary):,} rows, shifted pool {len(shifted):,} rows")

    configs = [("psi", 0.10), ("psi", 0.20), ("psi", 0.25), ("ks", 0.10), ("mean", 4.0)]
    severities = [0.0, 0.25, 0.5, 1.0]
    results = {"window_size": args.window, "reps": args.reps,
               "pre_requests": PRE_REQUESTS, "post_requests": POST_REQUESTS,
               "configs": [], "false_alarms": []}

    t0 = time.time()
    for detector, threshold in configs:
        entry = {"detector": detector, "threshold": threshold, "by_severity": []}
        for severity in severities:
            latencies, detections = [], 0
            for rep in range(args.reps):
                rng = np.random.default_rng(1000 * rep + int(severity * 100))
                rows = make_stream(stationary, shifted, severity, rng)
                out = run_config(artifact, rows, detector, threshold, args.window, 1)
                if out["latency_requests"] is not None:
                    detections += 1
                    latencies.append(out["latency_requests"])
            entry["by_severity"].append({
                "severity": severity,
                "detection_rate": detections / args.reps,
                "median_latency_requests": float(np.median(latencies)) if latencies else None,
                "p90_latency_requests": float(np.percentile(latencies, 90)) if latencies else None,
                "n_detected": detections,
            })
            med = np.median(latencies) if latencies else None
            print(f"{detector:5s} thr {threshold:5.2f} severity {severity:4.2f}: "
                  f"detected {detections}/{args.reps}, median latency "
                  f"{'n/a' if med is None else int(med)} requests")
        results["configs"].append(entry)

    # False alarm rate on a stream that never drifts.
    for detector, threshold in configs:
        n_alarms, alarms_per_run = 0, []
        for rep in range(args.reps):
            rng = np.random.default_rng(7000 + rep)
            rows = make_stream(stationary, shifted, 0.0, rng)
            out = run_config(artifact, rows, detector, threshold, args.window, 1)
            n_alarms += out["n_alarms"]
            alarms_per_run.append(out["n_alarms"])
        total_requests = args.reps * len(rows)
        results["false_alarms"].append({
            "detector": detector, "threshold": threshold,
            "alarms_per_1000_requests": 1000 * n_alarms / total_requests,
            "runs_with_any_alarm": int(sum(1 for a in alarms_per_run if a > 0)),
            "reps": args.reps,
        })
        print(f"false alarms {detector} thr {threshold}: "
              f"{1000 * n_alarms / total_requests:.2f} per 1000 requests")

    results["elapsed_seconds"] = round(time.time() - t0, 1)
    with open(ROOT / args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"wrote {ROOT / args.out} in {results['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
