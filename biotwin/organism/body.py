"""Organism — whole-body integration of the organ systems.

The top of the hierarchy (Cells → Tissues → Organs → Systems → **Organism**). The
systems are coupled through global circulating state into one body that responds as a
whole. The representative integration is an **exercise response** coupling three
systems:

  - metabolic   : glucose / insulin (peripheral uptake rises with activity);
  - cardiovascular: heart rate / cardiac output (rises with metabolic demand);
  - respiratory : blood oxygen (delivered ∝ cardiac output, consumed ∝ activity).

Activity raises glucose uptake (glucose falls), drives heart rate up (more delivery),
and perturbs blood oxygen — a coordinated whole-body response with recovery. The
organism state maps to the twin's `PatientState` contract, connecting this whole
simulation substrate to the dynamics-core / recovery layers.

Deterministic ODEs, RK4 in a jitted scan.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from biotwin.core.contracts import (
    BiologicalScale,
    BiologyVersion,
    PatientState,
    ScaleState,
)

_VARS = ("glucose", "insulin", "heart_rate", "oxygen")


class OrganismParams(eqx.Module):
    # metabolic
    glucose_setpoint: float = 5.0
    hepatic_basal: float = 2.0
    hepatic_ki: float = 1.0
    uptake_basal: float = 0.1
    insulin_sensitivity: float = 0.5
    exercise_uptake: float = 0.6        # activity-driven (insulin-independent) uptake
    beta_sensitivity: float = 0.6
    insulin_clearance: float = 0.3
    # cardiovascular
    resting_hr: float = 1.0
    activity_hr_gain: float = 1.5       # heart-rate rise at full activity
    tau_hr: float = 0.5
    # respiratory
    o2_setpoint: float = 1.0
    o2_delivery_per_hr: float = 1.2     # delivery ∝ cardiac output (∝ HR)
    o2_basal_consume: float = 1.0
    o2_exercise_consume: float = 1.4
    # activity schedule (exercise bout)
    exercise_start: float = 5.0
    exercise_end: float = 10.0


class OrganismState(eqx.Module):
    glucose: Array
    insulin: Array
    heart_rate: Array
    oxygen: Array


@dataclass
class OrganismTrajectory:
    ts: Array
    glucose: np.ndarray
    insulin: np.ndarray
    heart_rate: np.ndarray
    oxygen: np.ndarray
    final: OrganismState

    def window_mean(self, arr, t0, t1) -> float:
        m = (np.asarray(self.ts) >= t0) & (np.asarray(self.ts) < t1)
        return float(np.mean(arr[m])) if m.any() else float("nan")


def _activity(t, p: OrganismParams):
    return jnp.where((t >= p.exercise_start) & (t < p.exercise_end), 1.0, 0.0)


class OrganismModel(eqx.Module):
    params: OrganismParams = OrganismParams()

    def _rhs(self, y, t):
        p = self.params
        glucose, insulin, hr, o2 = y[0], y[1], y[2], y[3]
        a = _activity(t, p)
        # metabolic
        hepatic = p.hepatic_basal / (1.0 + insulin / p.hepatic_ki)
        uptake = (p.uptake_basal + p.insulin_sensitivity * insulin + p.exercise_uptake * a) * glucose
        dG = hepatic - uptake
        dI = p.beta_sensitivity * jnp.clip(glucose - p.glucose_setpoint, 0.0, None) \
            - p.insulin_clearance * insulin
        # cardiovascular: HR tracks activity demand
        target_hr = p.resting_hr + p.activity_hr_gain * a
        dHR = (target_hr - hr) / p.tau_hr
        # respiratory: O2 delivered by cardiac output, consumed by activity
        dO2 = p.o2_delivery_per_hr * hr * (1.0 - o2) - (p.o2_basal_consume + p.o2_exercise_consume * a) * o2
        return jnp.array([dG, dI, dHR, dO2])

    @functools.partial(jax.jit, static_argnums=(4,))
    def _scan(self, y0, t0, t1, n_steps):
        dt = (t1 - t0) / n_steps

        def step(carry, _):
            y, t = carry
            k1 = self._rhs(y, t)
            k2 = self._rhs(y + 0.5 * dt * k1, t + 0.5 * dt)
            k3 = self._rhs(y + 0.5 * dt * k2, t + 0.5 * dt)
            k4 = self._rhs(y + dt * k3, t + dt)
            y2 = jnp.clip(y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), 0.0, None)
            return (y2, t + dt), y2

        (yf, _), ys = jax.lax.scan(step, (y0, t0), None, length=n_steps)
        return yf, ys

    def simulate(self, t0: float, t1: float, *, n_save: int = 200, dt: float = 0.01,
                 state0: OrganismState | None = None) -> OrganismTrajectory:
        p = self.params
        if state0 is None:
            y0 = jnp.array([p.glucose_setpoint, 0.5, p.resting_hr, p.o2_setpoint])
        else:
            y0 = jnp.array([float(state0.glucose), float(state0.insulin),
                            float(state0.heart_rate), float(state0.oxygen)])
        n_steps = max(int(np.ceil((float(t1) - float(t0)) / dt)), n_save)
        yf, ys = self._scan(y0, float(t0), float(t1), n_steps)
        idx = np.linspace(0, n_steps - 1, n_save).round().astype(int)
        ys = np.asarray(ys)
        return OrganismTrajectory(
            ts=jnp.linspace(t0, t1, n_save),
            glucose=ys[idx, 0], insulin=ys[idx, 1], heart_rate=ys[idx, 2], oxygen=ys[idx, 3],
            final=OrganismState(glucose=yf[0], insulin=yf[1], heart_rate=yf[2], oxygen=yf[3]),
        )


def to_patient_state(state: OrganismState, patient_id: str, timestamp: float = 0.0) -> PatientState:
    """Map the organism state onto the twin's PatientState contract (organism scale)
    — the bridge from this whole simulation substrate to the dynamics-core / recovery
    layers."""
    mean = np.array([float(state.glucose), float(state.insulin),
                     float(state.heart_rate), float(state.oxygen)])
    scale = ScaleState(mean=mean, cov_diag=np.full(len(_VARS), 0.01), names=list(_VARS))
    return PatientState(
        patient_id=patient_id,
        scales={BiologicalScale.ORGANISM: scale},
        version=BiologyVersion(),
        timestamp=timestamp,
    )
