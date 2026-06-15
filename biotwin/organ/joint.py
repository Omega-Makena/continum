"""Musculoskeletal organ — a joint actuated by agonist/antagonist muscles.

A bone segment rotates about a revolute joint under gravity, joint damping, and the
opposing torques of a **flexor** and an **extensor** Hill-type muscle. State is
(theta, omega, activation_flexor, activation_extensor); the multibody dynamics are
integrated with RK4 in a jitted scan. A joint is an organ (per the biological
hierarchy); this is the biomechanics counterpart of the contractile organ.

Co-contraction of both muscles stiffens the joint without moving it; an imbalance
positions it — real motor control.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .muscle import MuscleParams, activation_rate, muscle_force


class JointState(eqx.Module):
    theta: Array       # joint angle (rad); 0 = hanging at rest
    omega: Array       # angular velocity
    act_flex: Array    # flexor activation in [0,1]
    act_ext: Array     # extensor activation in [0,1]


class JointParams(eqx.Module):
    inertia: float = 0.167
    mass: float = 2.0
    g: float = 9.81
    l_com: float = 0.25
    damping: float = 2.0
    moment_arm: float = 0.05
    theta_opt: float = 0.0       # angle at which muscles are at optimal length
    muscle: MuscleParams = MuscleParams()


@dataclass
class JointTrajectory:
    ts: Array
    theta: Array
    omega: Array
    final: JointState


class JointOrgan(eqx.Module):
    params: JointParams = JointParams()

    def _rhs(self, y, exc_flex, exc_ext):
        p = self.params
        mp = p.muscle
        theta, omega, a_flex, a_ext = y[0], y[1], y[2], y[3]
        r = p.moment_arm
        # flexor shortens with flexion (+theta); extensor with extension (-theta)
        f_flex = muscle_force(a_flex, mp.l_opt - r * (theta - p.theta_opt), -r * omega, mp)
        f_ext = muscle_force(a_ext, mp.l_opt + r * (theta - p.theta_opt), r * omega, mp)
        gravity = p.mass * p.g * p.l_com * jnp.sin(theta)
        domega = (r * f_flex - r * f_ext - gravity - p.damping * omega) / p.inertia
        return jnp.array([
            omega, domega,
            activation_rate(a_flex, exc_flex, mp), activation_rate(a_ext, exc_ext, mp),
        ])

    @functools.partial(jax.jit, static_argnums=(6,))
    def _scan(self, y0, exc_flex, exc_ext, t0, t1, n_steps):
        dt = (t1 - t0) / n_steps

        def step(y, _):
            k1 = self._rhs(y, exc_flex, exc_ext)
            k2 = self._rhs(y + 0.5 * dt * k1, exc_flex, exc_ext)
            k3 = self._rhs(y + 0.5 * dt * k2, exc_flex, exc_ext)
            k4 = self._rhs(y + dt * k3, exc_flex, exc_ext)
            y2 = y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            y2 = y2.at[2:].set(jnp.clip(y2[2:], 0.0, 1.0))   # activations bounded
            return y2, y2

        yf, ys = jax.lax.scan(step, y0, None, length=n_steps)
        return yf, ys

    def simulate(self, excitation_flexor: float, excitation_extensor: float,
                 t0: float, t1: float, *, state0: JointState | None = None,
                 n_save: int = 200, dt: float = 0.005) -> JointTrajectory:
        s0 = state0 or JointState(theta=jnp.asarray(0.0), omega=jnp.asarray(0.0),
                                  act_flex=jnp.asarray(0.0), act_ext=jnp.asarray(0.0))
        y0 = jnp.array([float(s0.theta), float(s0.omega), float(s0.act_flex), float(s0.act_ext)])
        n_steps = max(int(np.ceil((float(t1) - float(t0)) / dt)), n_save)
        yf, ys = self._scan(y0, float(excitation_flexor), float(excitation_extensor),
                            float(t0), float(t1), n_steps)
        ys = jnp.concatenate([y0[None], ys], axis=0)
        idx = jnp.asarray(np.linspace(0, n_steps, n_save).round().astype(int))
        sel = ys[idx]
        return JointTrajectory(
            ts=jnp.linspace(t0, t1, n_save), theta=sel[:, 0], omega=sel[:, 1],
            final=JointState(theta=yf[0], omega=yf[1], act_flex=yf[2], act_ext=yf[3]),
        )
