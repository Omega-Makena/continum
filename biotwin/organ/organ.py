"""Organ framework + the secretory/endocrine organ exemplar.

An organ is a vascularized functional unit built from tissue, with a systemic
interface: an **afferent** blood-borne input drives the cells, and an **efferent**
function (a secreted product) is the organ's output to the body. This is the
organ-level abstraction every organ shares — afferent → cellular response →
efferent function — instantiated here as an endocrine organ (e.g. glucose → β-cell
→ insulin): a blood signal up-regulates a secretion gene; organ output is total
secretion.

Reuses the tissue substrate: `cell_step` for cell biology and the field machinery
for vascular oxygen perfusion. New organ types slot into the same framework by
changing the input coupling and the function read-out.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from biotwin.cell.population import cell_step
from biotwin.cell.signalling import receptor_response
from biotwin.cell.state import CellParams, CellState
from biotwin.tissue import fields as F
from biotwin.tissue.fields import Grid


class OrganState(eqx.Module):
    cells: CellState
    oxygen: Float[Array, "n n"]


class OrganParams(eqx.Module):
    cell: CellParams = CellParams()
    grid: Grid = Grid(n=21)
    # vascular perfusion
    vessel_positions: Float[Array, "V 2"] = eqx.field(default_factory=lambda: jnp.zeros((1, 2)))
    o2_supply: float = 4.0
    o2_diffusion: float = 1.0
    o2_decay: float = 0.05
    o2_consume: float = 0.2
    # systemic interface (afferent blood signal -> efferent secretion)
    input_target_gene: int = eqx.field(default=0, static=True)
    input_gain: float = 1.0
    secretion_gene: int = eqx.field(default=0, static=True)
    secretion_rate: float = 1.0


@dataclass
class OrganTrajectory:
    ts: Array
    output: np.ndarray          # efferent organ function over time
    population: np.ndarray
    final: OrganState

    def steady_output(self) -> float:
        """Mean output over the last third of the trajectory."""
        k = max(len(self.output) // 3, 1)
        return float(np.mean(self.output[-k:]))


class OrganModel(eqx.Module):
    params: OrganParams = OrganParams()

    @functools.partial(jax.jit, static_argnums=(5,))
    def _scan(self, state0: OrganState, blood_input, t0, t1, n_steps, key):
        p = self.params
        grid = p.grid
        dt = (t1 - t0) / n_steps
        g = state0.cells.gene.shape[1]
        vessel_src = p.o2_supply * F.deposit(
            F.zeros(grid), p.vessel_positions, jnp.ones(p.vessel_positions.shape[0]),
            jnp.ones(p.vessel_positions.shape[0], bool), grid,
        )

        def step(carry, _):
            st, k = carry
            k, ksub = jax.random.split(k)
            cells, o2 = st.cells, st.oxygen
            pos, alive = cells.pos, cells.alive

            consume = F.deposit(F.zeros(grid), pos, -p.o2_consume * jnp.ones(pos.shape[0]),
                                alive, grid)
            o2 = F.rd_step(o2, diffusion=p.o2_diffusion, decay=p.o2_decay,
                           source=vessel_src + consume, dx=grid.dx, dt=dt)
            o2_local = F.sample(o2, pos, grid)

            # afferent blood signal drives the input gene (uniform across the organ)
            blood = blood_input * jnp.ones(pos.shape[0])
            input_signal = receptor_response(blood, g, target_gene=p.input_target_gene,
                                             gain=p.input_gain)
            cells2, _ = cell_step(cells, p.cell, ksub, dt, nutrient=o2_local,
                                  extra_signal=input_signal)

            # efferent function: total secretion of the product gene by live cells
            output = p.secretion_rate * jnp.sum(
                cells2.gene[:, p.secretion_gene] * cells2.alive.astype(cells2.gene.dtype)
            )
            return (OrganState(cells=cells2, oxygen=o2), k), (output, jnp.sum(cells2.alive))

        (final, _), (out_s, pop_s) = jax.lax.scan(step, (state0, key), None, length=n_steps)
        return final, out_s, pop_s

    def simulate(self, cells: CellState, blood_input: float, t0: float, t1: float, key,
                 *, n_save: int = 60, dt: float = 0.05) -> OrganTrajectory:
        n_steps = max(int(np.ceil((float(t1) - float(t0)) / dt)), n_save)
        state0 = OrganState(cells=cells, oxygen=F.zeros(self.params.grid))
        final, out_s, pop_s = self._scan(state0, float(blood_input),
                                         float(t0), float(t1), n_steps, key)
        idx = np.linspace(0, n_steps - 1, n_save).round().astype(int)
        return OrganTrajectory(
            ts=jnp.linspace(t0, t1, n_save),
            output=np.asarray(out_s)[idx], population=np.asarray(pop_s)[idx], final=final,
        )
