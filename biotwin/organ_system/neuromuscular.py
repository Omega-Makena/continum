"""Neuromuscular organ system — closed-loop sensorimotor control of a joint.

The nervous system couples to the musculoskeletal organ: a feedback controller
(a stretch-reflex / proprioceptive loop) reads the joint angle and velocity and sets
the agonist/antagonist muscle excitations to drive the joint toward a target angle.
The negative feedback (error → muscle drive → motion → error ↓) makes joint position
a regulated set-point — the neural coupling type of organ system, complementing the
endocrine coupling of the metabolic system.

Reuses the JointOrgan biomechanics; the controller is the new (neural) layer. The
control law is recomputed each step from the joint state (closed loop) and held
across the RK4 substages.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from biotwin.organ.joint import JointOrgan, JointParams, JointState


class NeuromuscularParams(eqx.Module):
    joint: JointParams = JointParams()
    kp: float = 4.0              # proprioceptive position gain (reflex stiffness)
    kd: float = 1.0             # velocity gain (reflex damping)
    cocontraction: float = 0.05  # baseline co-activation (joint stiffness/tone)


@dataclass
class NeuromuscularTrajectory:
    ts: Array
    theta: Array
    final: JointState


class NeuromuscularSystem(eqx.Module):
    params: NeuromuscularParams = NeuromuscularParams()

    def _control(self, y, target):
        """Reflex control law -> (flexor, extensor) excitations from joint state."""
        p = self.params
        ctrl = p.kp * (target - y[0]) - p.kd * y[1]
        exc_flex = jnp.clip(p.cocontraction + jnp.clip(ctrl, 0.0, None), 0.0, 1.0)
        exc_ext = jnp.clip(p.cocontraction + jnp.clip(-ctrl, 0.0, None), 0.0, 1.0)
        return exc_flex, exc_ext

    @functools.partial(jax.jit, static_argnums=(5,))
    def _scan(self, y0, target, t0, t1, n_steps):
        joint = JointOrgan(self.params.joint)
        dt = (t1 - t0) / n_steps

        def step(y, _):
            exc_flex, exc_ext = self._control(y, target)   # closed-loop, held over RK4
            k1 = joint._rhs(y, exc_flex, exc_ext)
            k2 = joint._rhs(y + 0.5 * dt * k1, exc_flex, exc_ext)
            k3 = joint._rhs(y + 0.5 * dt * k2, exc_flex, exc_ext)
            k4 = joint._rhs(y + dt * k3, exc_flex, exc_ext)
            y2 = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            y2 = y2.at[2:].set(jnp.clip(y2[2:], 0.0, 1.0))
            return y2, y2

        yf, ys = jax.lax.scan(step, y0, None, length=n_steps)
        return yf, ys

    def reach(self, target_angle: float, t0: float, t1: float, *,
              n_save: int = 200, dt: float = 0.005) -> NeuromuscularTrajectory:
        """Drive the joint from rest toward `target_angle` under reflex control."""
        y0 = jnp.array([0.0, 0.0, 0.0, 0.0])
        n_steps = max(int(np.ceil((float(t1) - float(t0)) / dt)), n_save)
        yf, ys = self._scan(y0, float(target_angle), float(t0), float(t1), n_steps)
        ys = jnp.concatenate([y0[None], ys], axis=0)
        idx = jnp.asarray(np.linspace(0, n_steps, n_save).round().astype(int))
        return NeuromuscularTrajectory(
            ts=jnp.linspace(t0, t1, n_save), theta=ys[idx][:, 0],
            final=JointState(theta=yf[0], omega=yf[1], act_flex=yf[2], act_ext=yf[3]),
        )
