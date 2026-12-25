"""Windowed drift monitor with hysteresis.

How it works:
  - At startup it takes a reference sample (a slice of the training data).
  - Every prediction appends one row of feature values to the current window.
  - When the window fills, it runs every configured detector on every monitored
    feature, then clears the window.
  - An alarm is raised only after `consecutive` windows in a row cross the
    threshold. That hysteresis is what turns a noisy per-window test into an
    alert a human can act on; the cost is `consecutive` windows of extra latency,
    which the experiment measures rather than assumes.

The monitor never sees labels. That is the honest constraint of production
monitoring: you find out about covariate drift immediately and about
performance decay only when outcomes arrive, which can be weeks later.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .detectors import (DEFAULT_THRESHOLDS, DetectorResult, ks, mean_shift_z, psi,
                        psi_categorical)


@dataclass
class DriftEvent:
    feature: str
    detector: str
    statistic: float
    threshold: float
    window_index: int
    n_samples: int
    consecutive: int


@dataclass
class MonitorConfig:
    window_size: int = 200
    consecutive: int = 1
    thresholds: dict = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    detectors: tuple = ("psi", "ks", "mean")


class WindowMonitor:
    """Sliding-window univariate drift detection.

    Parameters
    ----------
    reference: dict of feature name -> reference values (numeric array or, for
        categorical features, a dict of value -> count).
    numeric_features / categorical_features: which detector family to use.
    """

    def __init__(self, reference: dict, numeric_features: list[str],
                 categorical_features: list[str] | None = None,
                 config: MonitorConfig | None = None):
        self.reference = reference
        self.numeric_features = list(numeric_features)
        self.categorical_features = list(categorical_features or [])
        self.config = config or MonitorConfig()
        self.window: dict[str, deque] = {f: deque(maxlen=self.config.window_size)
                                         for f in self.numeric_features + self.categorical_features}
        self.window_index = 0
        self.n_seen = 0
        self.streak: dict[tuple[str, str], int] = {}
        self.alarms: list[DriftEvent] = []
        self.last_results: list[DetectorResult] = []
        self.history: list[dict] = []

    def observe(self, row: dict) -> list[DriftEvent]:
        """Add one request's features. Returns any alarms raised by this row."""
        for f in self.numeric_features + self.categorical_features:
            if f in row:
                self.window[f].append(row[f])
        self.n_seen += 1
        if len(next(iter(self.window.values()))) < self.config.window_size:
            return []
        return self._check_window()

    def _check_window(self) -> list[DriftEvent]:
        self.window_index += 1
        events: list[DriftEvent] = []
        results: list[DetectorResult] = []
        for f in self.numeric_features:
            current = np.array(self.window[f], dtype=float)
            ref = np.asarray(self.reference[f], dtype=float)
            for det in self.config.detectors:
                if det == "psi":
                    stat = psi(ref, current)
                elif det == "ks":
                    stat, _ = ks(ref, current)
                elif det == "mean":
                    stat = mean_shift_z(ref, current)
                else:
                    continue
                thr = self.config.thresholds[det]
                over = stat > thr
                results.append(DetectorResult(f, det, stat, thr, over, len(current)))
                key = (f, det)
                self.streak[key] = self.streak.get(key, 0) + 1 if over else 0
                if over and self.streak[key] == self.config.consecutive:
                    event = DriftEvent(f, det, stat, thr, self.window_index,
                                       len(current), self.streak[key])
                    events.append(event)
                    self.alarms.append(event)
        for f in (self.categorical_features if "psi" in self.config.detectors else []):
            current = np.array([str(v) for v in self.window[f]], dtype=object)
            stat = psi_categorical(self.reference[f], current)
            thr = self.config.thresholds["psi"]
            over = stat > thr
            results.append(DetectorResult(f, "psi_categorical", stat, thr, over, len(current)))
            key = (f, "psi_categorical")
            self.streak[key] = self.streak.get(key, 0) + 1 if over else 0
            if over and self.streak[key] == self.config.consecutive:
                event = DriftEvent(f, "psi_categorical", stat, thr, self.window_index,
                                   len(current), self.streak[key])
                events.append(event)
                self.alarms.append(event)

        self.last_results = results
        self.history.append({
            "window_index": self.window_index,
            "n_seen": self.n_seen,
            "n_alarms": len(events),
            "max_psi": max((r.statistic for r in results if r.detector == "psi"), default=0.0),
        })
        for f in self.window:
            self.window[f].clear()
        return events

    def summary(self) -> dict:
        """State for the /drift endpoint."""
        return {
            "n_seen": self.n_seen,
            "windows_evaluated": self.window_index,
            "window_size": self.config.window_size,
            "consecutive_windows_required": self.config.consecutive,
            "thresholds": self.config.thresholds,
            "n_alarms": len(self.alarms),
            "last_window": [
                {"feature": r.feature, "detector": r.detector, "statistic": round(r.statistic, 4),
                 "threshold": r.threshold, "drift": r.drift}
                for r in self.last_results
            ],
        }
