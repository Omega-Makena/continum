"""Cell cycle and growth.

Explicit G1 / S / G2 / M phases tracked by a progress variable `cycle` in [0, 1).
The G1→S restriction checkpoint is growth- and energy-gated: a cell advances
through G1 only as fast as it is "ready" (big enough and energised), so small or
starved daughters dwell in G1 (quiescence) until they grow. S/G2/M run at the base
rate once committed. Division fires when the cycle completes (M end).

Growth: volume accumulates with available energy and splits in half at division.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

# phase labels
G1, S, G2, M = 0, 1, 2, 3
_G1_END, _S_END, _G2_END = 0.4, 0.7, 0.9


def cell_phase(cycle: Float[Array, " M"]) -> Array:
    """Map cycle progress to a phase label."""
    return jnp.where(
        cycle < _G1_END, G1,
        jnp.where(cycle < _S_END, S, jnp.where(cycle < _G2_END, G2, M)),
    ).astype(jnp.int32)


def readiness(
    volume: Float[Array, " M"],
    energy: Float[Array, " M"],
    *,
    size_checkpoint: float,
    energy_checkpoint: float,
    steepness: float = 8.0,
) -> Float[Array, " M"]:
    """G1/S restriction-point readiness in [0,1]: smooth gate on size AND energy."""
    big = jax.nn.sigmoid(steepness * (volume - size_checkpoint))
    fed = jax.nn.sigmoid(steepness * (energy - energy_checkpoint))
    return big * fed


def cycle_rate(
    cycle: Float[Array, " M"],
    ready: Float[Array, " M"],
    base_rate: float,
) -> Float[Array, " M"]:
    """Cycle-advance rate: gated by readiness while in G1, full rate once committed."""
    in_g1 = cycle < _G1_END
    return base_rate * jnp.where(in_g1, ready, 1.0)


def growth_deriv(
    volume: Float[Array, " M"],
    energy: Float[Array, " M"],
    *,
    growth_rate: float,
    max_volume: float,
) -> Float[Array, " M"]:
    """d(volume)/dt: energy-fuelled growth toward a maximum size."""
    return growth_rate * energy * jnp.clip(max_volume - volume, 0.0, None)
