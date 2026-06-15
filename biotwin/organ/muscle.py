"""Hill-type muscle model (for the musculoskeletal organ).

Active force F = a · F_max · f_L(l) · f_V(v) plus a passive parallel-elastic term,
where `a` is neural activation (first-order dynamics toward excitation), `f_L` the
force-length relation (peak at optimal length), and `f_V` the force-velocity
relation. The actuator that spans a joint in the musculoskeletal organ. Pure JAX,
no Python branches on traced values.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float


class MuscleParams(eqx.Module):
    f_max: float = 250.0       # peak isometric force (N)
    l_opt: float = 0.10        # optimal fibre length (m)
    v_max: float = 0.5         # max shortening velocity (m/s)
    fl_width: float = 0.5      # force-length width (normalised)
    k_pe: float = 3.0          # passive parallel-elastic stiffness
    tau_act: float = 0.05      # activation time constant (s)


def force_length(l_norm, width: float):
    return jnp.exp(-(((l_norm - 1.0) / width) ** 2))


def force_velocity(v_m, v_max: float):
    vt = v_m / v_max
    shortening = (1.0 + vt) / (1.0 - vt / 0.25)
    lengthening = 1.4 - 0.4 * jnp.exp(-5.0 * vt)
    return jnp.clip(jnp.where(vt <= 0.0, shortening, lengthening), 0.0, 1.5)


def passive_force(l_norm, p: MuscleParams):
    return p.f_max * p.k_pe * jnp.clip(l_norm - 1.0, 0.0, None) ** 2


def muscle_force(activation, l_m, v_m, p: MuscleParams) -> Float[Array, ""]:
    l_norm = l_m / p.l_opt
    active = activation * p.f_max * force_length(l_norm, p.fl_width) * force_velocity(v_m, p.v_max)
    return jnp.clip(active + passive_force(l_norm, p), 0.0, None)


def activation_rate(activation, excitation, p: MuscleParams):
    return (excitation - activation) / p.tau_act
