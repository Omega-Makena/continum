"""Metabolic-endocrine organ system — glucose-insulin homeostasis.

An organ *system* is several organs coupled by circulation and endocrine signalling
into a regulated whole. The canonical example is glucose homeostasis: organs exchange
through shared circulating pools (blood **glucose** and **insulin**), with feedback —

  - liver      : produces glucose (hepatic output, suppressed by insulin);
  - periphery  : takes up glucose (basal + insulin-stimulated);
  - pancreas   : secretes insulin in response to blood glucose above set-point;
  - gut        : glucose intake (meals).

The negative feedback (glucose → insulin → uptake ↑ + hepatic output ↓ → glucose) is
what makes it a *system*: it regulates blood glucose to a set-point. Each organ is a
flux into the shared pools — the extensible pattern for coupling organs. (This is the
Bergman-style minimal model; losing the insulin feedback is diabetes — for later.)

Deterministic ODEs integrated by RK4 in a jitted scan.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array


class MetabolicParams(eqx.Module):
    glucose_setpoint: float = 5.0       # target blood glucose
    hepatic_basal: float = 2.0          # liver glucose output at zero insulin
    hepatic_ki: float = 1.0             # insulin level that halves hepatic output
    uptake_basal: float = 0.1           # insulin-independent uptake rate
    insulin_sensitivity: float = 0.5    # insulin-stimulated uptake (periphery)
    beta_sensitivity: float = 0.6       # pancreatic insulin secretion gain
    insulin_clearance: float = 0.3
    meal_amplitude: float = 0.0         # glucose intake pulse height
    meal_time: float = 2.0
    meal_width: float = 0.5


class MetabolicState(eqx.Module):
    glucose: Array
    insulin: Array


@dataclass
class MetabolicTrajectory:
    ts: Array
    glucose: np.ndarray
    insulin: np.ndarray
    final: MetabolicState


def _hepatic_output(insulin, p: MetabolicParams):
    return p.hepatic_basal / (1.0 + insulin / p.hepatic_ki)     # liver, insulin-suppressed


def _peripheral_uptake(glucose, insulin, p: MetabolicParams):
    return (p.uptake_basal + p.insulin_sensitivity * insulin) * glucose


def _pancreas_secretion(glucose, p: MetabolicParams):
    return p.beta_sensitivity * jnp.clip(glucose - p.glucose_setpoint, 0.0, None)


def _meal(t, p: MetabolicParams):
    return p.meal_amplitude * jnp.exp(-(((t - p.meal_time) / p.meal_width) ** 2))


class MetabolicSystem(eqx.Module):
    params: MetabolicParams = MetabolicParams()

    def _rhs(self, y, t):
        p = self.params
        glucose, insulin = y[0], y[1]
        dG = _hepatic_output(insulin, p) - _peripheral_uptake(glucose, insulin, p) + _meal(t, p)
        dI = _pancreas_secretion(glucose, p) - p.insulin_clearance * insulin
        return jnp.array([dG, dI])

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

    def simulate(self, t0: float, t1: float, *, glucose0: float | None = None,
                 insulin0: float = 0.5, n_save: int = 200, dt: float = 0.01) -> MetabolicTrajectory:
        g0 = self.params.glucose_setpoint if glucose0 is None else glucose0
        y0 = jnp.array([float(g0), float(insulin0)])
        n_steps = max(int(np.ceil((float(t1) - float(t0)) / dt)), n_save)
        yf, ys = self._scan(y0, float(t0), float(t1), n_steps)
        idx = np.linspace(0, n_steps - 1, n_save).round().astype(int)
        ys = np.asarray(ys)
        return MetabolicTrajectory(
            ts=jnp.linspace(t0, t1, n_save), glucose=ys[idx, 0], insulin=ys[idx, 1],
            final=MetabolicState(glucose=yf[0], insulin=yf[1]),
        )
