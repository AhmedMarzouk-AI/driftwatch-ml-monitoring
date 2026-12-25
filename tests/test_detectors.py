"""Tests for the drift detectors, including the failure that motivated smoothing."""

import numpy as np

from driftwatch.detectors import ks, mean_shift_z, psi, psi_categorical


def test_psi_is_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(5000)
    assert psi(a, a) < 1e-6


def test_psi_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.standard_normal(5000)
    near = rng.standard_normal(2000) + 0.2
    far = rng.standard_normal(2000) + 1.5
    assert psi(ref, ref[:2000]) < 0.05
    assert psi(ref, near) < psi(ref, far)
    assert psi(ref, far) > 0.25


def test_psi_handles_constant_reference():
    ref = np.zeros(1000)
    assert psi(ref, np.ones(200)) >= 0.0  # no exception, no NaN


def test_ks_detects_location_shift():
    rng = np.random.default_rng(1)
    ref = rng.standard_normal(2000)
    assert ks(ref, ref[:500])[0] < 0.06
    assert ks(ref, ref[:500] + 1.0)[0] > 0.4


def test_mean_shift_z_is_in_standard_errors():
    rng = np.random.default_rng(2)
    ref = rng.standard_normal(2000)
    # A shift of one standard deviation with n=200 is ~14 standard errors.
    assert mean_shift_z(ref, ref[:200] + 1.0) > 10
    assert mean_shift_z(ref, ref[:200]) < 3


def test_categorical_psi_does_not_explode_on_unseen_category():
    """Regression test for the bug found during the experiment.

    An unsmoothed PSI gives an unseen category a contribution proportional to
    log(1/epsilon), so one rare value in a 200-row window fires an alarm. With
    additive smoothing the same window stays quiet.
    """
    reference = {"a": 4800, "b": 180, "c": 20}
    current = np.array(["a"] * 198 + ["d"] * 2)
    assert psi_categorical(reference, current) < 0.25
