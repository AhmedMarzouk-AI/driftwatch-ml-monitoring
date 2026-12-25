"""Tests for windowing, hysteresis and the alarm contract."""

import numpy as np

from driftwatch.monitor import MonitorConfig, WindowMonitor


def make_monitor(window=50, consecutive=1, detector="psi", threshold=0.2):
    rng = np.random.default_rng(0)
    reference = {"x": rng.standard_normal(2000), "y": rng.standard_normal(2000)}
    cfg = MonitorConfig(window_size=window, consecutive=consecutive,
                        thresholds={"psi": threshold, "ks": 0.1, "mean": 4.0},
                        detectors=(detector,))
    return WindowMonitor(reference, ["x", "y"], [], cfg)


def test_no_alarm_before_the_window_fills():
    m = make_monitor(window=100)
    for _ in range(99):
        assert m.observe({"x": 0.0, "y": 0.0}) == []
    assert m.window_index == 0


def test_window_triggers_one_check():
    m = make_monitor(window=100)
    events = []
    for _ in range(100):
        events += m.observe({"x": 0.0, "y": 0.0})
    assert m.window_index == 1
    # A window of exact zeros against a standard normal reference is drift.
    assert events, "expected an alarm on a fully shifted window"


def test_hysteresis_requires_consecutive_windows():
    m = make_monitor(window=50, consecutive=2)
    alarms = 0
    for _ in range(50 * 3):
        alarms += len(m.observe({"x": 5.0, "y": 5.0}))
    # Three drifted windows in a row, two monitored features: the alarm fires
    # once per feature, on the second window, and never again.
    assert alarms == 2
    assert {e.feature for e in m.alarms} == {"x", "y"}
    assert all(e.consecutive == 2 for e in m.alarms)
    assert all(e.window_index == 2 for e in m.alarms)


def test_summary_shape():
    m = make_monitor(window=20)
    for _ in range(20):
        m.observe({"x": 0.0, "y": 0.0})
    s = m.summary()
    assert s["windows_evaluated"] == 1
    assert s["n_seen"] == 20
    assert all("feature" in r for r in s["last_window"])
