"""TissueModel — cells coupled to the microenvironment (one jitted scan).

A tissue is a cell population embedded in a continuum microenvironment:
  - oxygen / nutrient perfused from a vessel network and consumed by cells
    (so dense tissue far from vessels goes hypoxic → necrotic cores);
  - a morphogen field from an organizer that forms a gradient and patterns cell
    fate position-dependently (French-flag patterning);
  - an ECM field cells secrete and degrade.

Each step advances the fields by reaction-diffusion (with cell sources/sinks),
samples them at each cell, and updates the cells via the shared `cell_step`
(oxygen → metabolism, morphogen → GRN). Everything is one compiled scan.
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

from . import fields as F
from . import polarity as pol
from .fields import Grid


class TissueState(eqx.Module):
    cells: CellState
    oxygen: Float[Array, "n n"]
    morphogen: Float[Array, "n n"]
    ecm: Float[Array, "n n"]


class TissueParams(eqx.Module):
    cell: CellParams = CellParams()
    grid: Grid = Grid(n=21)
    # vascular oxygen/nutrient perfusion
    vessel_positions: Float[Array, "V 2"] = eqx.field(default_factory=lambda: jnp.zeros((1, 2)))
    o2_supply: float = 3.0
    o2_diffusion: float = 1.0
    o2_decay: float = 0.05
    o2_consume: float = 0.4
    # morphogen patterning from an organizer slab (nodes with x < organizer_x)
    organizer_x: float = -6.0
    morphogen_supply: float = 4.0
    morphogen_diffusion: float = 1.0
    morphogen_decay: float = 0.15
    morphogen_target_gene: int = eqx.field(default=0, static=True)
    morphogen_gain: float = 0.4
    # ECM secreted and degraded by cells; low ECM -> anoikis (detachment death)
    ecm_secrete: float = 0.3
    ecm_degrade: float = 0.05
    anoikis_threshold: float = 0.0     # local ECM below this drives apoptosis
    anoikis_strength: float = 0.0
    # basement membrane (epithelial architecture): anchor cells into a monolayer
    basement_y: float = -10.0
    basement_rest_height: float = 1.0
    basement_strength: float = 0.0     # 0 = no basement membrane


@dataclass
class TissueTrajectory:
    ts: Array
    cell_alive: Array
    cell_ctype: Array
    cell_pos: Array
    oxygen: Array          # (n_save, n, n)
    morphogen: Array
    final: TissueState

    def population_series(self) -> np.ndarray:
        return np.asarray(jnp.sum(self.cell_alive, axis=1))


class TissueModel(eqx.Module):
    params: TissueParams = TissueParams()

    @functools.partial(jax.jit, static_argnums=(4,))
    def _scan(self, state0: TissueState, t0, t1, n_steps, key):
        p = self.params
        grid = p.grid
        dt = (t1 - t0) / n_steps
        g = state0.cells.gene.shape[1]

        # static source fields (computed once)
        vessel_src = p.o2_supply * F.deposit(
            F.zeros(grid), p.vessel_positions, jnp.ones(p.vessel_positions.shape[0]),
            jnp.ones(p.vessel_positions.shape[0], bool), grid,
        )
        xcoord = grid.origin[0] + grid.dx * jnp.arange(grid.n)
        organizer_src = p.morphogen_supply * (xcoord < p.organizer_x).astype(jnp.float32)[:, None] \
            * jnp.ones((grid.n, grid.n))

        def step(carry, _):
            st, k = carry
            k, ksub = jax.random.split(k)
            cells, o2, morph, ecm = st.cells, st.oxygen, st.morphogen, st.ecm
            pos, alive = cells.pos, cells.alive

            # --- oxygen: vessels supply, cells consume, diffuse/decay --------
            consume = F.deposit(F.zeros(grid), pos, -p.o2_consume * jnp.ones(pos.shape[0]),
                                alive, grid)
            o2 = F.rd_step(o2, diffusion=p.o2_diffusion, decay=p.o2_decay,
                           source=vessel_src + consume, dx=grid.dx, dt=dt)

            # --- morphogen: organizer source, diffuse/decay ------------------
            morph = F.rd_step(morph, diffusion=p.morphogen_diffusion, decay=p.morphogen_decay,
                              source=organizer_src, dx=grid.dx, dt=dt)

            # --- ECM: cells secrete, ECM degrades (non-diffusible) -----------
            ecm_src = F.deposit(F.zeros(grid), pos, p.ecm_secrete * jnp.ones(pos.shape[0]),
                                alive, grid)
            ecm = F.rd_step(ecm, diffusion=0.0, decay=p.ecm_degrade, source=ecm_src,
                            dx=grid.dx, dt=dt)

            # --- sample microenvironment at cells, update cells --------------
            o2_local = F.sample(o2, pos, grid)
            morph_local = F.sample(morph, pos, grid)
            morph_signal = receptor_response(morph_local, g,
                                             target_gene=p.morphogen_target_gene,
                                             gain=p.morphogen_gain)
            ecm_local = F.sample(ecm, pos, grid)
            anoikis = p.anoikis_strength * jnp.clip(p.anoikis_threshold - ecm_local, 0.0, None)
            bforce = pol.basement_force(pos, alive, membrane_y=p.basement_y,
                                        rest_height=p.basement_rest_height,
                                        strength=p.basement_strength)
            cells2, _ = cell_step(cells, p.cell, ksub, dt, nutrient=o2_local,
                                  extra_signal=morph_signal, death_signal=anoikis,
                                  extra_force=bforce)

            st2 = TissueState(cells=cells2, oxygen=o2, morphogen=morph, ecm=ecm)
            return (st2, k), (cells2.alive, cells2.ctype, cells2.pos, o2, morph)

        (final, _), outs = jax.lax.scan(step, (state0, key), None, length=n_steps)
        return final, outs

    def simulate(self, state0: TissueState, t0: float, t1: float, key, *,
                 n_save: int = 60, dt: float = 0.05) -> TissueTrajectory:
        n_steps = max(int(np.ceil((float(t1) - float(t0)) / dt)), n_save)
        final, (alive_s, ctype_s, pos_s, o2_s, morph_s) = self._scan(
            state0, float(t0), float(t1), n_steps, key
        )
        idx = jnp.asarray(np.linspace(0, n_steps - 1, n_save).round().astype(int))
        return TissueTrajectory(
            ts=jnp.linspace(t0, t1, n_save),
            cell_alive=alive_s[idx], cell_ctype=ctype_s[idx], cell_pos=pos_s[idx],
            oxygen=o2_s[idx], morphogen=morph_s[idx], final=final,
        )


def seed_tissue(cells: CellState, grid: Grid) -> TissueState:
    """Wrap a seeded cell population in an empty microenvironment."""
    return TissueState(cells=cells, oxygen=F.zeros(grid), morphogen=F.zeros(grid),
                       ecm=F.zeros(grid))
