"""CellPopulationModel — cellular simulation from the cells up (one jitted scan).

Each step, for the fixed-capacity masked population:
  1. intracellular GRN SDE update (Euler-Maruyama), masked to live cells;
  2. cell-cycle clock advance + fate readout (differentiation);
  3. apoptosis: stochastic death clears alive slots;
  4. division: eligible cells stochastically divide, each daughter filling one
     dead slot via a fixed-shape matching (k-th divider -> k-th free slot).

Variable population size is handled entirely by the `alive` mask, so the whole
simulation stays one compiled scan. Upper scales (tissue morphology) are built by
treating the resulting cells as graph nodes — they EMERGE from this layer.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Int, PRNGKeyArray

from .grn import cell_type, lateral_signal, neighbour_signal, toggle_drift
from .state import FATE_A, FATE_B, CellParams, CellState


@dataclass
class CellTrajectory:
    """Subsampled population history + final state."""

    ts: Array
    alive_series: Bool[Array, "n M"]
    ctype_series: Int[Array, "n M"]
    pos_series: Array          # (n, M, k) — positions, for the emergent tissue graph
    gene_series: Array         # (n, M, G) — intracellular state
    final: CellState

    def state_at(self, i: int) -> CellState:
        """Reconstruct a CellState at saved index i (for the cells->tissue bridge)."""
        return CellState(
            gene=self.gene_series[i],
            ctype=self.ctype_series[i],
            pos=self.pos_series[i],
            age=jnp.zeros(self.alive_series.shape[1]),
            alive=self.alive_series[i],
        )

    def population_series(self) -> np.ndarray:
        return np.asarray(jnp.sum(self.alive_series, axis=1))

    def fate_counts(self) -> dict[str, np.ndarray]:
        live = self.alive_series
        ct = self.ctype_series
        return {
            "A": np.asarray(jnp.sum((ct == FATE_A) & live, axis=1)),
            "B": np.asarray(jnp.sum((ct == FATE_B) & live, axis=1)),
            "differentiated": np.asarray(jnp.sum((ct != 0) & live, axis=1)),
        }


class CellPopulationModel(eqx.Module):
    params: CellParams = CellParams()

    @functools.partial(jax.jit, static_argnums=(4,))
    def _scan(self, state0: CellState, t0, t1, n_steps, key):
        p = self.params
        dt = (t1 - t0) / n_steps
        sqrt_dt = jnp.sqrt(dt)
        M, G = state0.gene.shape

        def step(carry, _):
            st, k = carry
            k, k_noise, k_death, k_div, k_dn, k_pj = jax.random.split(k, 6)
            gene, ctype, pos, age, alive = st.gene, st.ctype, st.pos, st.age, st.alive
            alive_f = alive.astype(gene.dtype)

            # 1. intracellular GRN update (masked to live cells)
            #    signal = population mean-field + spatial-neighbour (juxtacrine)
            signal = lateral_signal(gene, alive, p) + neighbour_signal(gene, pos, alive, p)
            drift = toggle_drift(gene, p, signal)
            noise = sqrt_dt * p.sigma * jax.random.normal(k_noise, (M, G))
            gene = gene + alive_f[:, None] * (drift * dt + noise)
            gene = jnp.clip(gene, 0.0, None)

            # 2. cell-cycle clock + differentiation readout
            age = age + alive_f * dt
            ctype = jnp.where(alive, cell_type(gene, p.type_margin), ctype)

            # 3. apoptosis
            p_death = 1.0 - jnp.exp(-p.death_rate * dt)
            dying = alive & (jax.random.uniform(k_death, (M,)) < p_death)
            alive = alive & ~dying

            # 4. division -> fill dead slots (fixed-shape matching)
            eligible = alive & (age > p.cycle_time)
            p_div = 1.0 - jnp.exp(-p.div_rate * dt)
            dividing = eligible & (jax.random.uniform(k_div, (M,)) < p_div)
            dead = ~alive

            div_idx = jnp.where(dividing, size=M, fill_value=-1)[0]   # dividers, padded -1
            slot_idx = jnp.where(dead, size=M, fill_value=-1)[0]       # free slots, padded -1
            valid = (div_idx >= 0) & (slot_idx >= 0)                   # k-th pair valid?
            parents = jnp.where(valid, div_idx, 0)
            slots = jnp.where(valid, slot_idx, M)                      # M -> dropped by 'drop'

            dnoise = p.div_noise * jax.random.normal(k_dn, (M, G))
            daughter_gene = jnp.clip(gene[parents] + dnoise, 0.0, None)

            daughter_pos = pos[parents] + p.pos_jitter * jax.random.normal(
                k_pj, (M, pos.shape[1])
            )
            gene = gene.at[slots].set(daughter_gene, mode="drop")
            ctype = ctype.at[slots].set(ctype[parents], mode="drop")
            pos = pos.at[slots].set(daughter_pos, mode="drop")
            age = age.at[slots].set(0.0, mode="drop")
            alive = alive.at[slots].set(True, mode="drop")
            # parent re-enters the cycle
            parent_slots = jnp.where(valid, div_idx, M)
            age = age.at[parent_slots].set(0.0, mode="drop")

            st2 = CellState(gene=gene, ctype=ctype, pos=pos, age=age, alive=alive)
            return (st2, k), (alive, ctype, pos, gene)

        (final, _), (alive_s, ctype_s, pos_s, gene_s) = jax.lax.scan(
            step, (state0, key), None, length=n_steps
        )
        return final, alive_s, ctype_s, pos_s, gene_s

    def simulate(
        self,
        state0: CellState,
        t0: float,
        t1: float,
        key: PRNGKeyArray,
        *,
        n_save: int = 100,
        dt: float = 0.05,
    ) -> CellTrajectory:
        """Run the cellular simulation over [t0, t1]; return a subsampled history
        of occupancy + fate plus the final state. One compiled scan."""
        n_steps = max(int(np.ceil((float(t1) - float(t0)) / dt)), n_save)
        final, alive_s, ctype_s, pos_s, gene_s = self._scan(
            state0, float(t0), float(t1), n_steps, key
        )
        idx = jnp.asarray(np.linspace(0, n_steps - 1, n_save).round().astype(int))
        return CellTrajectory(
            ts=jnp.linspace(t0, t1, n_save),
            alive_series=alive_s[idx],
            ctype_series=ctype_s[idx],
            pos_series=pos_s[idx],
            gene_series=gene_s[idx],
            final=final,
        )
