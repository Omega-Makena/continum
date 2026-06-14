"""Cell metabolism — nutrient availability and energy (ATP) charge.

Without a full reaction-diffusion nutrient PDE, local nutrient is set by spatial
crowding: dense regions deplete it (hypoxic/necrotic cores in tumours). Each cell
maintains an energy charge in [0,1] that fills from nutrient uptake and drains with
basal + growth demand. Energy gates the cell cycle (cycle.py) and survival
(statemachine.py): starvation collapses energy → cycle arrest → necrosis.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float


def local_crowding(
    pos: Float[Array, "M k"],
    alive: Bool[Array, " M"],
    radius: float,
) -> Float[Array, " M"]:
    """Number of live neighbours within `radius` of each cell (competition proxy)."""
    diff = pos[:, None, :] - pos[None, :, :]
    d2 = jnp.sum(diff ** 2, axis=-1)
    m = pos.shape[0]
    near = (d2 < radius ** 2) & alive[None, :] & ~jnp.eye(m, dtype=bool)
    return jnp.sum(near.astype(jnp.float32), axis=1)


def local_nutrient(
    crowding: Float[Array, " M"],
    supply: float,
    half_crowd: float,
) -> Float[Array, " M"]:
    """Available nutrient per cell: the environmental supply diluted by local
    crowding (Michaelis-like). `half_crowd` neighbours halve availability."""
    return supply / (1.0 + crowding / half_crowd)


def energy_deriv(
    energy: Float[Array, " M"],
    nutrient_local: Float[Array, " M"],
    *,
    uptake: float,
    basal_cost: float,
    growth_demand: Float[Array, " M"] | float,
) -> Float[Array, " M"]:
    """d(energy)/dt: charge fills from nutrient uptake (saturating toward 1) and
    drains with basal + growth demand. Equilibrium energy rises with nutrient."""
    fill = uptake * nutrient_local * (1.0 - energy)
    drain = (basal_cost + growth_demand) * energy
    return fill - drain
