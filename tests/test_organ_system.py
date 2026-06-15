"""Tests for the metabolic organ system (glucose-insulin homeostasis)."""

import numpy as np

from biotwin.organ_system import MetabolicParams, MetabolicSystem


def test_glucose_converges_to_setpoint_band():
    # from a hyperglycaemic start, the feedback drives glucose back near set-point
    sys = MetabolicSystem(MetabolicParams())
    traj = sys.simulate(0.0, 30.0, glucose0=12.0)
    assert 4.0 < traj.glucose[-1] < 7.0            # regulated near setpoint (5)
    assert traj.glucose[-1] < traj.glucose[0]      # came down


def test_meal_response_returns_toward_baseline():
    sys = MetabolicSystem(MetabolicParams(meal_amplitude=8.0, meal_time=3.0, meal_width=0.5))
    traj = sys.simulate(0.0, 30.0)
    peak = float(np.max(traj.glucose))
    assert peak > traj.glucose[0] + 1.0            # the meal raises glucose
    assert traj.glucose[-1] < peak - 1.0           # then insulin clears it back down


def test_insulin_feedback_is_what_regulates_glucose():
    # losing the pancreatic feedback (beta_sensitivity=0) -> sustained hyperglycaemia
    healthy = MetabolicSystem(MetabolicParams()).simulate(0.0, 30.0, glucose0=12.0)
    diabetic = MetabolicSystem(MetabolicParams(beta_sensitivity=0.0)).simulate(0.0, 30.0,
                                                                               glucose0=12.0)
    assert diabetic.glucose[-1] > healthy.glucose[-1] + 3.0
    assert diabetic.insulin[-1] < 0.05             # no insulin without the feedback


def test_higher_insulin_sensitivity_lowers_glucose():
    lo = MetabolicSystem(MetabolicParams(insulin_sensitivity=0.3)).simulate(0.0, 30.0).glucose[-1]
    hi = MetabolicSystem(MetabolicParams(insulin_sensitivity=1.0)).simulate(0.0, 30.0).glucose[-1]
    assert hi < lo                                 # more insulin-sensitive -> lower glucose


def test_metabolic_deterministic():
    sys = MetabolicSystem(MetabolicParams(meal_amplitude=5.0))
    a = sys.simulate(0.0, 10.0)
    b = sys.simulate(0.0, 10.0)
    np.testing.assert_allclose(a.glucose, b.glucose)


# --------------------------------------------------------------------------- #
# neuromuscular system (closed-loop motor control of the joint)
# --------------------------------------------------------------------------- #
from biotwin.organ_system import NeuromuscularSystem, NeuromuscularParams  # noqa: E402


def test_neuromuscular_reaches_toward_target():
    sys = NeuromuscularSystem(NeuromuscularParams(kp=8.0, kd=1.5))
    th = float(sys.reach(0.6, 0.0, 6.0).final.theta)
    assert th > 0.25                               # actively flexed toward the target
    assert th < 0.8                                # not wildly overshooting


def test_higher_target_higher_angle():
    sys = NeuromuscularSystem(NeuromuscularParams(kp=8.0, kd=1.5))
    lo = float(sys.reach(0.3, 0.0, 6.0).final.theta)
    hi = float(sys.reach(0.8, 0.0, 6.0).final.theta)
    assert hi > lo                                 # commanded position tracks the target


def test_neuromuscular_deterministic():
    sys = NeuromuscularSystem()
    a = sys.reach(0.5, 0.0, 4.0, n_save=50)
    b = sys.reach(0.5, 0.0, 4.0, n_save=50)
    np.testing.assert_allclose(np.asarray(a.theta), np.asarray(b.theta))
