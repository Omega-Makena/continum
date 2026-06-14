"""Intracellular gene-regulatory network — the toggle switch.

Two mutually-repressive genes (a, b) — the canonical bistable differentiation
motif. The symmetric state is unstable; noise and lateral signalling break the
symmetry, driving each cell into one of two fates (high-a / high-b). Cell type is
read out from which gene won. This is the real intracellular kinetics that the
upper scales build on.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float

from .state import FATE_A, FATE_B, PROGENITOR, CellParams


def toggle_drift(
    gene: Float[Array, "M 2"],
    p: CellParams,
    signal: Float[Array, "M 2"] | float = 0.0,
) -> Float[Array, "M 2"]:
    """dg/dt for the two-gene toggle switch.

    a' = alpha + beta * K^n/(K^n + b^n) - gamma*a + signal_a
    b' = alpha + beta * K^n/(K^n + a^n) - gamma*b + signal_b
    """
    a = gene[..., 0]
    b = gene[..., 1]
    Kn = p.hill_K ** p.hill_n
    rep_by_b = Kn / (Kn + b ** p.hill_n)      # b represses a
    rep_by_a = Kn / (Kn + a ** p.hill_n)      # a represses b
    da = p.alpha + p.beta * rep_by_b - p.gamma * a
    db = p.alpha + p.beta * rep_by_a - p.gamma * b
    out = jnp.stack([da, db], axis=-1)
    return out + signal


def lateral_signal(
    gene: Float[Array, "M 2"],
    alive: Float[Array, " M"],
    p: CellParams,
) -> Float[Array, "M 2"]:
    """Mean-field lateral inhibition: each gene is repressed by the live-population
    mean of the *same* gene, so a fate that becomes common suppresses itself —
    promoting fate diversity (Notch/Delta-like community effect).

    Always computed (zero when `p.lateral == 0`); no Python branch on the traced
    parameter, so it is jit-safe inside the scan."""
    alive_f = alive.astype(gene.dtype)
    denom = jnp.maximum(jnp.sum(alive_f), 1.0)
    mean_gene = jnp.sum(gene * alive_f[:, None], axis=0) / denom   # (2,)
    return -p.lateral * mean_gene[None, :]


def neighbour_signal(
    gene: Float[Array, "M 2"],
    pos: Float[Array, "M k"],
    alive: Float[Array, " M"],
    p: CellParams,
) -> Float[Array, "M 2"]:
    """Juxtacrine spatial-neighbour lateral inhibition (Notch/Delta-like).

    Each cell is repressed by the mean expression of its spatial neighbours
    (cells within `signal_radius`), so adjacent cells are pushed toward *opposite*
    fates — producing emergent spatial patterning on the tissue contact graph,
    not just a population-wide mean field. Always computed (zero when
    `signal_strength == 0`); jit-safe (no Python branch on a traced param).
    """
    m = pos.shape[0]
    diff = pos[:, None, :] - pos[None, :, :]
    d2 = jnp.sum(diff ** 2, axis=-1)
    adj = (d2 < p.signal_radius ** 2) & (alive[:, None] & alive[None, :]) & ~jnp.eye(m, dtype=bool)
    a_f = adj.astype(gene.dtype)
    deg = jnp.maximum(jnp.sum(a_f, axis=1, keepdims=True), 1.0)
    neigh_mean = (a_f @ gene) / deg                    # (M, G) mean neighbour expression
    return -p.signal_strength * neigh_mean


def cell_type(gene: Float[Array, "M 2"], margin: float) -> Array:
    """Fate readout: which gene dominates, else progenitor."""
    a = gene[..., 0]
    b = gene[..., 1]
    return jnp.where(
        a > b + margin, FATE_A,
        jnp.where(b > a + margin, FATE_B, PROGENITOR),
    ).astype(jnp.int32)
