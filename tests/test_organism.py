"""Tests for the organism — whole-body integration of the organ systems."""

import numpy as np

from biotwin.core.contracts import BiologicalScale, PatientState
from biotwin.organism import OrganismModel, OrganismParams, to_patient_state


def test_exercise_couples_metabolic_and_cardiovascular():
    body = OrganismModel(OrganismParams(exercise_start=5.0, exercise_end=10.0))
    traj = body.simulate(0.0, 15.0)
    glc_rest = traj.window_mean(traj.glucose, 2.0, 5.0)
    glc_ex = traj.window_mean(traj.glucose, 6.0, 9.0)
    hr_rest = traj.window_mean(traj.heart_rate, 2.0, 5.0)
    hr_ex = traj.window_mean(traj.heart_rate, 6.0, 9.0)
    assert glc_ex < glc_rest          # exercise increases glucose uptake -> glucose falls
    assert hr_ex > hr_rest + 0.3      # heart rate rises with demand


def test_heart_rate_recovers_after_exercise():
    body = OrganismModel(OrganismParams(exercise_start=5.0, exercise_end=10.0))
    traj = body.simulate(0.0, 16.0)
    hr_ex = traj.window_mean(traj.heart_rate, 7.0, 10.0)
    hr_recover = traj.window_mean(traj.heart_rate, 14.0, 16.0)
    assert hr_recover < hr_ex - 0.3   # returns toward resting after exercise


def test_rest_is_stable():
    body = OrganismModel(OrganismParams(exercise_start=100.0, exercise_end=100.0))  # no exercise
    traj = body.simulate(0.0, 20.0)
    assert 4.0 < traj.glucose[-1] < 7.0          # glucose regulated
    assert abs(traj.heart_rate[-1] - 1.0) < 0.1   # HR at rest


def test_to_patient_state_bridge():
    body = OrganismModel()
    traj = body.simulate(0.0, 5.0)
    ps = to_patient_state(traj.final, patient_id="p1", timestamp=5.0)
    assert isinstance(ps, PatientState)
    assert ps.patient_id == "p1"
    assert BiologicalScale.ORGANISM in ps.scales
    assert ps.scales[BiologicalScale.ORGANISM].dim == 4


def test_organism_deterministic():
    body = OrganismModel()
    a = body.simulate(0.0, 8.0)
    b = body.simulate(0.0, 8.0)
    np.testing.assert_allclose(a.glucose, b.glucose)
    np.testing.assert_allclose(a.heart_rate, b.heart_rate)
