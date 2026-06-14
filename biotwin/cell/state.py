"""Cell population state + parameters.

The cell is the fundamental simulated unit (we build from the cells up). A cell
carries intracellular state (a gene-regulatory network — the real subcellular
kinetics), a type/fate, a position, a cell-cycle clock, and alive/dead status.

The population is a FIXED-CAPACITY buffer with an `alive` mask: division activates
a dead slot, death clears one. This keeps every operation a fixed shape so the
whole simulation is one jitted lax.scan (variable-N agent models otherwise can't
be vectorised in JAX). Capacity bounds the maximum cell count.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

# Cell-fate labels (read out from the GRN attractor)
PROGENITOR = 0
FATE_A = 1
FATE_B = 2


class CellState(eqx.Module):
    """Fixed-capacity cell population (a JAX pytree → usable as a scan carry)."""

    gene: Float[Array, "M G"]    # intracellular GRN state (>= 0)
    ctype: Int[Array, " M"]      # fate label (PROGENITOR/FATE_A/FATE_B)
    pos: Float[Array, "M k"]     # spatial position
    age: Float[Array, " M"]      # time since last division (cell-cycle clock)
    alive: Bool[Array, " M"]     # occupancy mask

    @property
    def capacity(self) -> int:
        return self.gene.shape[0]

    def n_alive(self) -> int:
        return int(jnp.sum(self.alive))


class CellParams(eqx.Module):
    """Parameters for the cell population (GRN + lifecycle)."""

    # --- intracellular toggle-switch GRN (mutually repressive genes a, b) ---
    alpha: float = 0.05          # basal production
    beta: float = 1.0            # max regulated production
    gamma: float = 1.0           # degradation rate
    hill_K: float = 0.5          # repression half-saturation
    hill_n: float = 4.0          # Hill cooperativity (>1 for bistability)
    sigma: float = 0.08          # expression noise

    # --- lateral signalling --------------------------------------------------
    lateral: float = 0.0         # mean-field lateral inhibition (population-wide)
    signal_radius: float = 1.5   # spatial neighbourhood for juxtacrine signalling
    signal_strength: float = 0.0 # >0: spatial-neighbour lateral inhibition (Notch/Delta)

    # --- differentiation readout -------------------------------------------
    type_margin: float = 0.15    # |a-b| beyond which a fate is called

    # --- lifecycle ----------------------------------------------------------
    cycle_time: float = 1.0      # minimum age before a cell may divide
    div_rate: float = 0.8        # division hazard scale once eligible (1/time)
    div_noise: float = 0.05      # asymmetry noise passed to the daughter
    pos_jitter: float = 0.1      # spatial offset of daughter from parent
    death_rate: float = 0.05     # apoptosis hazard scale (1/time)


def seed_population(
    n_init: int,
    capacity: int,
    key: PRNGKeyArray,
    *,
    gene0: float = 0.4,
    jitter: float = 0.05,
    n_genes: int = 2,
) -> CellState:
    """Seed `n_init` live progenitor cells (symmetric GRN near the saddle, so
    noise/signalling breaks symmetry into fates) in a buffer of `capacity`."""
    if n_init > capacity:
        raise ValueError(f"n_init {n_init} > capacity {capacity}")
    k1, k2 = jax.random.split(key)
    gene = gene0 + jitter * jax.random.normal(k1, (capacity, n_genes))
    gene = jnp.clip(gene, 0.0, None)
    ctype = jnp.full((capacity,), PROGENITOR, dtype=jnp.int32)
    pos = 2.0 * jax.random.uniform(k2, (capacity, 2)) - 1.0
    age = jnp.zeros((capacity,))
    alive = jnp.arange(capacity) < n_init
    return CellState(gene=gene, ctype=ctype, pos=pos, age=age, alive=alive)
