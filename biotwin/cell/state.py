"""Comprehensive cell-population state and parameters.

A cell carries its full internal condition — gene-regulatory state, size, cell-cycle
progress, lineage division count, energy charge, behavioural state, fate — plus a
spatial position. The population is a fixed-capacity, `alive`-masked buffer so the
whole multi-subsystem simulation runs in one jitted scan (population.py).

CellParams composes every subsystem's parameters (GRN, metabolism, cycle/growth,
state machine, signalling, mechanics).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from .grn import PROGENITOR, GRNSpec, toggle_switch
from .statemachine import PROLIFERATING


class CellState(eqx.Module):
    """Fixed-capacity cell population (a JAX pytree → a lax.scan carry)."""

    gene: Float[Array, "M G"]    # gene-regulatory state (>= 0)
    volume: Float[Array, " M"]   # cell size
    cycle: Float[Array, " M"]    # cell-cycle progress in [0, 1)
    divisions: Int[Array, " M"]  # lineage division count (replicative age)
    energy: Float[Array, " M"]   # ATP charge in [0, 1]
    cstate: Int[Array, " M"]     # behavioural state (PROLIFERATING/QUIESCENT/...)
    ctype: Int[Array, " M"]      # fate label (GRN read-out)
    pos: Float[Array, "M k"]     # spatial position
    alive: Bool[Array, " M"]     # occupancy mask

    @property
    def capacity(self) -> int:
        return self.gene.shape[0]

    def n_alive(self) -> int:
        return int(jnp.sum(self.alive))


class CellParams(eqx.Module):
    """All subsystem parameters for the cell population."""

    grn: GRNSpec = eqx.field(default_factory=toggle_switch)
    sigma: float = 0.06              # gene expression noise
    type_margin: float = 0.15        # fate read-out margin

    # metabolism
    nutrient_supply: float = 1.0
    crowd_radius: float = 1.5
    half_crowd: float = 6.0
    uptake: float = 1.5
    basal_cost: float = 0.3
    growth_demand: float = 0.6

    # cell cycle + growth
    cycle_rate: float = 0.5
    size_checkpoint: float = 1.0
    energy_checkpoint: float = 0.4
    growth_rate: float = 1.0
    max_volume: float = 2.0
    # terminal differentiation: fates with index >= postmitotic_fate stop cycling
    # (post-mitotic) and turn over at turnover_rate. -1 disables (all fates cycle).
    postmitotic_fate: int = eqx.field(default=-1, static=True)
    turnover_rate: float = 0.0

    # state machine
    quiescence_energy: float = 0.25
    contact_inhibit: float = 9.0
    max_divisions: int = 12
    necrosis_energy: float = 0.08
    apoptosis_crowd_threshold: float = 12.0
    apoptosis_steepness: float = 4.0
    death_exec_rate: float = 3.0
    spontaneous_apoptosis: float = 0.0   # per-time hazard of programmed death

    # signalling
    juxta_radius: float = 1.5
    juxta_strength: float = 0.0
    paracrine_scale: float = 2.0
    secretion_gene: int = eqx.field(default=0, static=True)
    receptor_gene: int = eqx.field(default=0, static=True)
    receptor_gain: float = 0.0

    # mechanics
    cell_radius: float = 0.5
    adhesion_range: float = 1.3
    repulsion: float = 2.0
    adhesion: float = 0.3
    mobility: float = 0.5
    chemotaxis: float = 0.0
    pos_jitter: float = 0.15

    @property
    def n_genes(self) -> int:
        return self.grn.n_genes


def seed_population(
    n_init: int,
    capacity: int,
    key: PRNGKeyArray,
    *,
    grn: GRNSpec | None = None,
    gene0: float = 0.4,
    jitter: float = 0.05,
    volume0: float = 1.2,
    energy0: float = 0.7,
) -> CellState:
    """Seed `n_init` live progenitor cells in a buffer of `capacity`."""
    if n_init > capacity:
        raise ValueError(f"n_init {n_init} > capacity {capacity}")
    grn = grn or toggle_switch()
    g = grn.n_genes
    k1, k2, k3 = jax.random.split(key, 3)
    gene = jnp.clip(gene0 + jitter * jax.random.normal(k1, (capacity, g)), 0.0, None)
    return CellState(
        gene=gene,
        volume=jnp.full((capacity,), float(volume0)),
        cycle=0.3 * jax.random.uniform(k3, (capacity,)),   # spread through G1
        divisions=jnp.zeros((capacity,), dtype=jnp.int32),
        energy=jnp.full((capacity,), float(energy0)),
        cstate=jnp.full((capacity,), PROLIFERATING, dtype=jnp.int32),
        ctype=jnp.full((capacity,), PROGENITOR, dtype=jnp.int32),
        pos=2.0 * jax.random.uniform(k2, (capacity, 2)) - 1.0,
        alive=jnp.arange(capacity) < n_init,
    )
