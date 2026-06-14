"""Cell mechanics: adhesion, repulsion, and migration.

Cells are soft spheres. Overlapping cells repel (volume exclusion); cells in
contact range adhere (cohesion); cells migrate by chemotaxis up a ligand gradient.
Motion is overdamped: dx/dt = mobility · F. This is the PhysiCell-style mechanical
layer that gives tissue real spatial structure and pushes daughters apart after
division.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

_EPS = 1e-6


def interaction_force(
    pos: Float[Array, "M k"],
    alive: Bool[Array, " M"],
    *,
    cell_radius: float,
    adhesion_range: float,
    repulsion: float,
    adhesion: float,
) -> Float[Array, "M k"]:
    """Net pairwise mechanical force on each cell.

    d < 2·cell_radius  -> repulsion (∝ overlap), pushes apart.
    2·cell_radius < d < adhesion_range -> adhesion, pulls together.
    """
    diff = pos[:, None, :] - pos[None, :, :]          # (M, M, k): i minus j
    dist = jnp.sqrt(jnp.sum(diff ** 2, axis=-1) + _EPS)
    direction = diff / dist[..., None]                # unit i<-j (points away from j)
    m = pos.shape[0]
    pair = (alive[:, None] & alive[None, :]) & ~jnp.eye(m, dtype=bool)

    contact = 2.0 * cell_radius
    overlap = jnp.clip(contact - dist, 0.0, None)
    f_rep = repulsion * overlap                       # >0 when overlapping
    in_adh = (dist >= contact) & (dist < adhesion_range)
    f_adh = -adhesion * (dist - contact) * in_adh     # <0 -> attractive

    mag = jnp.where(pair, f_rep + f_adh, 0.0)
    return jnp.sum(mag[..., None] * direction, axis=1)


def chemotaxis_force(
    ligand: Float[Array, " M"],
    pos: Float[Array, "M k"],
    alive: Bool[Array, " M"],
    *,
    radius: float,
    strength: float,
) -> Float[Array, "M k"]:
    """Drift up the local ligand gradient, estimated from neighbours
    (∝ Σ_j (ligand_j - ligand_i) · unit(j - i))."""
    diff = pos[None, :, :] - pos[:, None, :]          # j minus i (toward j)
    dist = jnp.sqrt(jnp.sum(diff ** 2, axis=-1) + _EPS)
    direction = diff / dist[..., None]
    m = pos.shape[0]
    near = (dist < radius) & (alive[None, :]) & ~jnp.eye(m, dtype=bool)
    dl = (ligand[None, :] - ligand[:, None]) * near.astype(pos.dtype)
    grad = jnp.sum(dl[..., None] * direction, axis=1)
    return strength * grad


def step_positions(
    pos: Float[Array, "M k"],
    force: Float[Array, "M k"],
    alive: Bool[Array, " M"],
    *,
    mobility: float,
    dt: float,
) -> Float[Array, "M k"]:
    """Overdamped position update (dead cells frozen)."""
    return pos + alive[:, None].astype(pos.dtype) * mobility * force * dt
