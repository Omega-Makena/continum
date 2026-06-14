"""Cell–cell signalling: juxtacrine (contact) and paracrine (diffusible field).

Juxtacrine: lateral inhibition between spatial neighbours (Notch/Delta) — adjacent
cells diverge. Paracrine: cells secrete a diffusible ligand whose concentration at
each cell is a distance-weighted sum over secretors (a Gaussian kernel standing in
for steady-state diffusion); receptors convert local ligand into a regulatory input
on the GRN. Both return a per-gene signal added to `grn_drift`.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float


def _adjacency(pos, alive, radius):
    diff = pos[:, None, :] - pos[None, :, :]
    d2 = jnp.sum(diff ** 2, axis=-1)
    m = pos.shape[0]
    return d2, (d2 < radius ** 2) & alive[None, :] & ~jnp.eye(m, dtype=bool)


def neighbour_inhibition(
    gene: Float[Array, "M G"],
    pos: Float[Array, "M k"],
    alive: Bool[Array, " M"],
    *,
    radius: float,
    strength: float,
) -> Float[Array, "M G"]:
    """Juxtacrine lateral inhibition: each gene repressed by the mean of its spatial
    neighbours' expression -> adjacent cells adopt opposite fates."""
    _, adj = _adjacency(pos, alive, radius)
    a_f = adj.astype(gene.dtype)
    deg = jnp.maximum(jnp.sum(a_f, axis=1, keepdims=True), 1.0)
    neigh_mean = (a_f @ gene) / deg
    return -strength * neigh_mean


def paracrine_field(
    secretion: Float[Array, " M"],
    pos: Float[Array, "M k"],
    alive: Bool[Array, " M"],
    *,
    length_scale: float,
) -> Float[Array, " M"]:
    """Steady-state ligand concentration at each cell from a Gaussian diffusion
    kernel over live secretors (self included)."""
    diff = pos[:, None, :] - pos[None, :, :]
    d2 = jnp.sum(diff ** 2, axis=-1)
    kernel = jnp.exp(-d2 / (2.0 * length_scale ** 2)) * alive[None, :].astype(pos.dtype)
    return kernel @ (secretion * alive.astype(pos.dtype))


def receptor_response(
    ligand: Float[Array, " M"],
    n_genes: int,
    *,
    target_gene: int,
    gain: float,
) -> Float[Array, "M G"]:
    """Convert local ligand into a regulatory input on one target gene (a receptor
    that drives `target_gene`)."""
    m = ligand.shape[0]
    out = jnp.zeros((m, n_genes))
    return out.at[:, target_gene].set(gain * ligand)
