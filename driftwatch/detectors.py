"""Drift detectors: three univariate tests, each with a different failure mode.

All detectors answer the same question: is the current window of feature values
drawn from the same distribution as the reference window? They differ in what
they are sensitive to and in how easy they are to explain to a non-specialist.

  PSI   (population stability index) - bin-based, works for numeric and
        categorical features, the standard in credit risk. Rule-of-thumb
        thresholds: <0.1 stable, 0.1-0.25 moderate, >0.25 shifted. Those
        thresholds are conventions, not laws, which is why this project measures
        what they actually cost in latency and false alarms.
  KS    (Kolmogorov-Smirnov) - maximum distance between two empirical CDFs, with
        a p-value. Sensitive to any difference in shape, including ones that do
        not matter for the model.
  MEAN  - a z-test on the difference of means. The cheapest to compute and the
        easiest to explain; blind to variance and shape changes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

EPS = 1e-6


@dataclass
class DetectorResult:
    feature: str
    detector: str
    statistic: float
    threshold: float
    drift: bool
    n_samples: int


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index between two numeric samples.

    Bin edges come from the reference quantiles, so the reference distribution is
    by construction 10% per bin. Empty current bins are smoothed with EPS rather
    than dropped: a feature that stops appearing entirely is maximum drift, not
    a division error.
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) == 0 or len(current) == 0:
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # degenerate (constant or near-constant) reference
        edges = np.array([-np.inf, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    ref_pct = np.maximum(ref_counts / max(len(reference), 1), EPS)
    cur_pct = np.maximum(cur_counts / max(len(current), 1), EPS)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def ks(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov: (statistic, p-value)."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) < 2 or len(current) < 2:
        return 0.0, 1.0
    res = stats.ks_2samp(reference, current)
    return float(res.statistic), float(res.pvalue)


def mean_shift_z(reference: np.ndarray, current: np.ndarray) -> float:
    """Standard error units between the two means: |mu_c - mu_r| / (sigma_r / sqrt(n))."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if len(reference) < 2 or len(current) == 0:
        return 0.0
    sigma = float(np.std(reference, ddof=1))
    if sigma < EPS:
        return 0.0
    return float(abs(np.mean(current) - np.mean(reference)) / (sigma / np.sqrt(len(current))))


def psi_categorical(reference_counts: dict, current_values: np.ndarray, bins: int = 0) -> float:
    """PSI for a categorical feature, using the observed proportions as bins."""
    # Values arrive as strings from JSON but can be NaN from a CSV replay, so
    # everything is coerced to str before comparison. NaN becomes "nan", which is
    # a legitimate category: a missing value is itself a value worth monitoring.
    current_values = np.asarray([str(v) for v in current_values], dtype=object)
    if len(current_values) == 0:
        return 0.0
    total_ref = sum(reference_counts.values())
    total_cur = len(current_values)
    categories = sorted(set(reference_counts) | set(np.unique(current_values).tolist()))
    k = max(len(categories), 1)
    # Additive (Laplace) smoothing on both sides. Without it, a category that
    # happened not to appear in a 5,000-row reference sample looks like infinite
    # drift the first time it shows up in a 200-row window, and the detector
    # fires on sampling noise alone. Half a count per category is the standard
    # choice and it is what makes the false-alarm rate below acceptable.
    value = 0.0
    for cat in categories:
        p = (reference_counts.get(cat, 0) + 0.5) / (total_ref + 0.5 * k)
        q = (float((current_values == cat).sum()) + 0.5) / (total_cur + 0.5 * k)
        value += (q - p) * np.log(q / p)
    return float(value)


# Default thresholds. These are the conventions, not tuned values; the
# experiment in scripts/detection_experiment.py sweeps them and reports the cost
# of each choice instead of asserting one is right.
DEFAULT_THRESHOLDS = {"psi": 0.2, "ks": 0.1, "mean": 4.0}
