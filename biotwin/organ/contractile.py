"""Contractile organ — a pumping chamber (heart-like biomechanics).

The chamber wall is a ring of nodes. Periodic **activation** (the excitation /
calcium transient of a heartbeat) drives active contraction: the wall's target
radius shrinks during systole and relaxes during diastole, so the enclosed area
(chamber volume) oscillates — the organ pumps. The functional read-outs are stroke
volume and ejection fraction.

This is organ-level biomechanics (active tension + passive elasticity, overdamped),
the contractile counterpart of the joint's multibody dynamics. Deterministic.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float


class ContractileParams(eqx.Module):
    n_nodes: int = eqx.field(default=24, static=True)
    rest_radius: float = 2.0
    contractility: float = 0.4     # fractional radius reduction at full activation
    frequency: float = 1.0         # beats per unit time
    k_radial: float = 4.0          # wall stiffness toward target radius
    k_neighbor: float = 1.0        # circumferential stiffness (even spacing)
    damping: float = 1.0


class ContractileState(eqx.Module):
    pos: Float[Array, "N 2"]


@dataclass
class ContractileTrajectory:
    ts: Array
    area: np.ndarray           # chamber volume over time
    final: ContractileState

    def ejection_fraction(self) -> float:
        a = self.area
        amax = float(np.max(a))
        return (amax - float(np.min(a))) / amax if amax > 0 else 0.0

    def stroke_volume(self) -> float:
        return float(np.max(self.area) - np.min(self.area))


def _polygon_area(pos: Float[Array, "N 2"]) -> Float[Array, ""]:
    """Shoelace area of the closed polygon through the nodes."""
    x, y = pos[:, 0], pos[:, 1]
    return 0.5 * jnp.abs(jnp.sum(x * jnp.roll(y, -1) - jnp.roll(x, -1) * y))


def activation(t, frequency: float) -> Float[Array, ""]:
    """Periodic excitation in [0,1] — a smooth systolic pulse each beat."""
    return jnp.clip(jnp.sin(2.0 * math.pi * frequency * t), 0.0, None) ** 2


def ring(params: ContractileParams) -> ContractileState:
    ang = jnp.linspace(0.0, 2.0 * jnp.pi, params.n_nodes, endpoint=False)
    pos = params.rest_radius * jnp.stack([jnp.cos(ang), jnp.sin(ang)], axis=-1)
    return ContractileState(pos=pos)


class ContractileOrgan(eqx.Module):
    params: ContractileParams = ContractileParams()

    @functools.partial(jax.jit, static_argnums=(4,))
    def _scan(self, state0: ContractileState, t0, t1, n_steps):
        p = self.params
        dt = (t1 - t0) / n_steps
        n = p.n_nodes

        def step(carry, _):
            st, t = carry
            pos = st.pos
            a = activation(t, p.frequency)
            r_target = p.rest_radius * (1.0 - p.contractility * a)

            centroid = jnp.mean(pos, axis=0)
            rel = pos - centroid
            cur_r = jnp.sqrt(jnp.sum(rel ** 2, axis=-1) + 1e-9)
            radial_dir = rel / cur_r[:, None]
            f_radial = -p.k_radial * (cur_r - r_target)[:, None] * radial_dir

            # circumferential springs to ring neighbours (target even spacing)
            l0 = 2.0 * r_target * jnp.sin(jnp.pi / n)
            nxt = jnp.roll(pos, -1, axis=0)
            prv = jnp.roll(pos, 1, axis=0)
            f_neighbor = _spring(pos, nxt, l0, p.k_neighbor) + _spring(pos, prv, l0, p.k_neighbor)

            pos = pos + (f_radial + f_neighbor) / p.damping * dt
            return (ContractileState(pos=pos), t + dt), _polygon_area(pos)

        (final, _), area = jax.lax.scan(step, (state0, t0), None, length=n_steps)
        return final, area

    def simulate(self, t0: float, t1: float, *, n_save: int = 200, dt: float = 0.005,
                 state0: ContractileState | None = None) -> ContractileTrajectory:
        state0 = state0 if state0 is not None else ring(self.params)
        n_steps = max(int(np.ceil((float(t1) - float(t0)) / dt)), n_save)
        final, area = self._scan(state0, float(t0), float(t1), n_steps)
        idx = np.linspace(0, n_steps - 1, n_save).round().astype(int)
        return ContractileTrajectory(ts=jnp.linspace(t0, t1, n_save),
                                     area=np.asarray(area)[idx], final=final)


def _spring(a, b, rest_len, k):
    d = a - b
    dist = jnp.sqrt(jnp.sum(d ** 2, axis=-1) + 1e-9)
    return -k * (dist - rest_len)[:, None] * (d / dist[:, None])
