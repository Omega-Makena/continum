"""CellPopulationModel — the full cellular simulation (one jitted scan).

Each step integrates every subsystem over the fixed-capacity, alive-masked
population:

  metabolism  : local crowding -> nutrient -> energy charge
  signalling  : juxtacrine inhibition + paracrine ligand field -> GRN input
  GRN         : configurable regulatory network update (+ noise), fate read-out
  cycle/growth: energy-gated G1 checkpoint, cycle advance, volume growth
  state       : proliferation / quiescence / senescence / apoptosis / necrosis
  division    : cycling cells that complete M split (fixed-shape birth matching)
  death       : apoptotic/necrotic cells are cleared
  mechanics   : adhesion / repulsion / chemotaxis move cells

Variable cell number is handled entirely by the `alive` mask; the scatter for
births/deaths uses fixed shapes, so the whole thing is one compiled scan.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, PRNGKeyArray

from . import cycle as cyc
from . import mechanics as mech
from . import metabolism as metab
from . import signalling as sig
from .grn import cell_fate, grn_drift
from .state import CellParams, CellState
from .statemachine import (
    APOPTOTIC,
    NECROTIC,
    PROLIFERATING,
    QUIESCENT,
    SENESCENT,
    is_dying,
    is_proliferating,
    update_cstate,
)


@dataclass
class CellTrajectory:
    ts: Array
    alive_series: Array
    ctype_series: Array
    cstate_series: Array
    pos_series: Array
    gene_series: Array
    final: CellState

    def population_series(self) -> np.ndarray:
        return np.asarray(jnp.sum(self.alive_series, axis=1))

    def state_counts(self) -> dict[str, np.ndarray]:
        live, cs = self.alive_series, self.cstate_series
        return {
            "proliferating": np.asarray(jnp.sum((cs == PROLIFERATING) & live, axis=1)),
            "quiescent": np.asarray(jnp.sum((cs == QUIESCENT) & live, axis=1)),
            "senescent": np.asarray(jnp.sum((cs == SENESCENT) & live, axis=1)),
            "apoptotic": np.asarray(jnp.sum((cs == APOPTOTIC) & live, axis=1)),
            "necrotic": np.asarray(jnp.sum((cs == NECROTIC) & live, axis=1)),
        }

    def fate_counts(self) -> dict[int, np.ndarray]:
        live, ct = self.alive_series, self.ctype_series
        fates = {}
        for f in range(int(ct.max()) + 1):
            fates[f] = np.asarray(jnp.sum((ct == f) & live, axis=1))
        return fates


def cell_step(st: CellState, p: CellParams, key, dt, *, nutrient=None, extra_signal=0.0,
              death_signal=0.0, extra_force=0.0):
    """One integrated update of the cell population — metabolism, signalling, GRN,
    cycle/growth, state machine, division, death, mechanics.

    `nutrient` (M,) overrides the crowding-based supply (e.g. an oxygen field
    sampled at each cell); `extra_signal` (M,G) adds an exogenous regulatory input
    (e.g. a morphogen); `death_signal` (M,) adds an external apoptotic drive (e.g.
    anoikis from low ECM). Returns the new state and the per-step outputs.
    """
    sqrt_dt = jnp.sqrt(dt)
    cap, g = st.gene.shape
    k_noise, k_death, k_apop, k_div, k_dn, k_pj, k_turn = jax.random.split(key, 7)
    gene, vol, cyc_, divs = st.gene, st.volume, st.cycle, st.divisions
    energy, cstate, ctype, pos, alive = st.energy, st.cstate, st.ctype, st.pos, st.alive
    af = alive.astype(gene.dtype)

    # --- metabolism ---------------------------------------------------------
    crowding = metab.local_crowding(pos, alive, p.crowd_radius)
    if nutrient is None:
        nutrient = metab.local_nutrient(crowding, p.nutrient_supply, p.half_crowd)
    prolif = is_proliferating(cstate)
    growth_demand = p.growth_demand * prolif.astype(gene.dtype)
    denergy = metab.energy_deriv(energy, nutrient, uptake=p.uptake,
                                 basal_cost=p.basal_cost, growth_demand=growth_demand)
    energy = jnp.clip(energy + af * denergy * dt, 0.0, 1.0)

    # --- signalling ---------------------------------------------------------
    juxta = sig.neighbour_inhibition(gene, pos, alive, radius=p.juxta_radius,
                                     strength=p.juxta_strength)
    ligand = sig.paracrine_field(gene[:, p.secretion_gene], pos, alive,
                                 length_scale=p.paracrine_scale)
    para = sig.receptor_response(ligand, g, target_gene=p.receptor_gene, gain=p.receptor_gain)
    signal = juxta + para + extra_signal

    # --- GRN ----------------------------------------------------------------
    dgene = grn_drift(gene, p.grn, signal)
    noise = sqrt_dt * p.sigma * jax.random.normal(k_noise, (cap, g))
    gene = jnp.clip(gene + af[:, None] * (dgene * dt + noise), 0.0, None)
    ctype = jnp.where(alive, cell_fate(gene, p.type_margin), ctype)

    # --- cycle + growth (terminally-differentiated fates are post-mitotic) ---
    # (postmitotic_fate is static, so this is a trace-time branch, not jnp.where)
    cycling = prolif if p.postmitotic_fate < 0 else prolif & (ctype < p.postmitotic_fate)
    ready = cyc.readiness(vol, energy, size_checkpoint=p.size_checkpoint,
                          energy_checkpoint=p.energy_checkpoint)
    rate = cyc.cycle_rate(cyc_, ready, p.cycle_rate) * cycling.astype(gene.dtype)
    cyc_ = cyc_ + af * rate * dt
    dvol = cyc.growth_deriv(vol, energy, growth_rate=p.growth_rate, max_volume=p.max_volume)
    vol = vol + af * dvol * dt

    # --- state machine ------------------------------------------------------
    apop_sig = jax.nn.sigmoid(p.apoptosis_steepness * (crowding - p.apoptosis_crowd_threshold))
    apop_sig = apop_sig + death_signal           # external drive (e.g. anoikis)
    cstate = update_cstate(cstate, energy, crowding, divs, apop_sig,
                           quiescence_energy=p.quiescence_energy, contact_inhibit=p.contact_inhibit,
                           max_divisions=p.max_divisions, necrosis_energy=p.necrosis_energy,
                           apoptosis_threshold=0.5)
    spont = jax.random.uniform(k_apop, (cap,)) < (1.0 - jnp.exp(-p.spontaneous_apoptosis * dt))
    cstate = jnp.where(alive & spont & is_proliferating(cstate), APOPTOTIC, cstate)

    # --- division (only cycling, i.e. non-post-mitotic, cells) --------------
    dividing = alive & cycling & is_proliferating(cstate) & (cyc_ >= 1.0)
    dead = ~alive
    div_idx = jnp.where(dividing, size=cap, fill_value=-1)[0]
    slot_idx = jnp.where(dead, size=cap, fill_value=-1)[0]
    valid = (div_idx >= 0) & (slot_idx >= 0)
    parents = jnp.where(valid, div_idx, 0)
    slots = jnp.where(valid, slot_idx, cap)
    parent_slots = jnp.where(valid, div_idx, cap)
    half_vol = vol[parents] * 0.5
    d_gene = jnp.clip(gene[parents] + p.sigma * jax.random.normal(k_dn, (cap, g)), 0.0, None)
    d_pos = pos[parents] + p.pos_jitter * jax.random.normal(k_pj, (cap, pos.shape[1]))
    gene = gene.at[slots].set(d_gene, mode="drop")
    vol = vol.at[slots].set(half_vol, mode="drop")
    vol = vol.at[parent_slots].multiply(0.5, mode="drop")
    cyc_ = cyc_.at[slots].set(0.0, mode="drop")
    cyc_ = cyc_.at[parent_slots].set(0.0, mode="drop")
    divs = divs.at[slots].set(divs[parents] + 1, mode="drop")
    divs = divs.at[parent_slots].add(1, mode="drop")
    energy = energy.at[slots].set(energy[parents], mode="drop")
    cstate = cstate.at[slots].set(PROLIFERATING, mode="drop")
    ctype = ctype.at[slots].set(ctype[parents], mode="drop")
    pos = pos.at[slots].set(d_pos, mode="drop")
    alive = alive.at[slots].set(True, mode="drop")

    # --- death execution ----------------------------------------------------
    executed = is_dying(cstate) & (
        jax.random.uniform(k_death, (cap,)) < (1.0 - jnp.exp(-p.death_exec_rate * dt))
    )
    alive = alive & ~executed
    # turnover of terminally-differentiated (post-mitotic) cells
    if p.postmitotic_fate >= 0:
        postmitotic = ctype >= p.postmitotic_fate
        turnover = alive & postmitotic & (
            jax.random.uniform(k_turn, (cap,)) < (1.0 - jnp.exp(-p.turnover_rate * dt))
        )
        alive = alive & ~turnover

    # --- mechanics ----------------------------------------------------------
    f = mech.interaction_force(pos, alive, cell_radius=p.cell_radius,
                               adhesion_range=p.adhesion_range, repulsion=p.repulsion,
                               adhesion=p.adhesion)
    f = f + mech.chemotaxis_force(ligand, pos, alive, radius=p.crowd_radius, strength=p.chemotaxis)
    f = f + extra_force                          # external force (e.g. basement-membrane anchorage)
    pos = mech.step_positions(pos, f, alive, mobility=p.mobility, dt=dt)

    st2 = CellState(gene=gene, volume=vol, cycle=cyc_, divisions=divs, energy=energy,
                    cstate=cstate, ctype=ctype, pos=pos, alive=alive)
    return st2, (alive, ctype, cstate, pos, gene)


class CellPopulationModel(eqx.Module):
    params: CellParams = CellParams()

    @functools.partial(jax.jit, static_argnums=(4,))
    def _scan(self, state0: CellState, t0, t1, n_steps, key):
        p = self.params
        dt = (t1 - t0) / n_steps

        def step(carry, _):
            st, k = carry
            k, ksub = jax.random.split(k)
            st2, outs = cell_step(st, p, ksub, dt)
            return (st2, k), outs

        (final, _), outs = jax.lax.scan(step, (state0, key), None, length=n_steps)
        return final, outs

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
        n_steps = max(int(np.ceil((float(t1) - float(t0)) / dt)), n_save)
        final, (alive_s, ctype_s, cstate_s, pos_s, gene_s) = self._scan(
            state0, float(t0), float(t1), n_steps, key
        )
        idx = jnp.asarray(np.linspace(0, n_steps - 1, n_save).round().astype(int))
        return CellTrajectory(
            ts=jnp.linspace(t0, t1, n_save),
            alive_series=alive_s[idx],
            ctype_series=ctype_s[idx],
            cstate_series=cstate_s[idx],
            pos_series=pos_s[idx],
            gene_series=gene_s[idx],
            final=final,
        )
