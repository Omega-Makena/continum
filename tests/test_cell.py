"""Comprehensive tests for the cellular level — each subsystem proven.

GRN (configurable + differentiation), metabolism (crowding->nutrient->energy),
cell cycle + growth + checkpoints, the behavioural state machine
(quiescence/senescence/necrosis), signalling, mechanics, and the integrated
population (growth, capacity, determinism).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biotwin.cell import (
    PROGENITOR,
    CellParams,
    CellPopulationModel,
    CellState,
    cell_fate,
    grn_drift,
    multi_fate,
    seed_population,
    toggle_switch,
)
from biotwin.cell import cycle as cyc
from biotwin.cell import mechanics as mech
from biotwin.cell import metabolism as metab
from biotwin.cell import statemachine as sm
from biotwin.cell.statemachine import NECROTIC, QUIESCENT, SENESCENT


# --------------------------------------------------------------------------- #
# 1. GRN
# --------------------------------------------------------------------------- #
def test_grn_drift_shape_and_fate_readout():
    spec = toggle_switch()
    g = jnp.array([[1.0, 0.1], [0.1, 1.0], [0.5, 0.5]])
    assert grn_drift(g, spec).shape == (3, 2)
    ct = np.asarray(cell_fate(g, margin=0.3))
    assert ct[0] == 1 and ct[1] == 2 and ct[2] == PROGENITOR


def test_configurable_multifate_attractors():
    # a 3-fate winner-take-all network has 3 distinct stable attractors
    spec = multi_fate(3)
    assert spec.n_genes == 3
    gene = jnp.array([[1.2, 0.1, 0.1], [0.1, 1.2, 0.1], [0.1, 0.1, 1.2]])
    st = CellState(
        gene=gene, volume=jnp.ones(3), cycle=jnp.zeros(3),
        divisions=jnp.zeros(3, jnp.int32), energy=jnp.ones(3),
        cstate=jnp.zeros(3, jnp.int32), ctype=jnp.zeros(3, jnp.int32),
        pos=jnp.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]]), alive=jnp.ones(3, bool),
    )
    model = CellPopulationModel(CellParams(
        grn=spec, sigma=0.02, cycle_rate=0.0, growth_rate=0.0,
        spontaneous_apoptosis=0.0, necrosis_energy=0.0, repulsion=0.0,
    ))
    traj = model.simulate(st, 0.0, 12.0, jax.random.PRNGKey(0), n_save=5)
    assert set(np.asarray(traj.final.ctype).tolist()) == {1, 2, 3}   # each holds its fate


def test_toggle_differentiates_into_both_fates():
    # cells carry a small per-cell fate bias (as from noise / asymmetric division);
    # the bistable toggle sharpens them into both committed fates.
    m = 40
    bias = jax.random.bernoulli(jax.random.PRNGKey(3), 0.5, (m,)).astype(jnp.float32)
    biased = jnp.stack([0.3 + 0.4 * bias, 0.3 + 0.4 * (1 - bias)], axis=1)
    cap = 64
    gene = jnp.concatenate([biased, jnp.full((cap - m, 2), 0.3)])
    st0 = CellState(
        gene=gene, volume=jnp.ones(cap), cycle=jnp.zeros(cap),
        divisions=jnp.zeros(cap, jnp.int32), energy=jnp.ones(cap),
        cstate=jnp.zeros(cap, jnp.int32), ctype=jnp.zeros(cap, jnp.int32),
        pos=20.0 * jax.random.uniform(jax.random.PRNGKey(9), (cap, 2)) - 10.0,  # spread out
        alive=jnp.arange(cap) < m,
    )
    model = CellPopulationModel(CellParams(
        grn=toggle_switch(), sigma=0.08, cycle_rate=0.0, growth_rate=0.0,
        spontaneous_apoptosis=0.0, necrosis_energy=0.0, repulsion=0.0,
    ))
    traj = model.simulate(st0, 0.0, 15.0, jax.random.PRNGKey(2), n_save=10)
    fates = traj.fate_counts()
    assert fates.get(1, np.zeros(1))[-1] > 0 and fates.get(2, np.zeros(1))[-1] > 0
    assert fates.get(0, np.zeros(1))[-1] < 5         # nearly all cells committed


# --------------------------------------------------------------------------- #
# 2. metabolism
# --------------------------------------------------------------------------- #
def test_crowding_and_nutrient():
    pos = jnp.array([[0.0, 0.0], [0.3, 0.0], [10.0, 10.0]])
    alive = jnp.array([True, True, True])
    cr = np.asarray(metab.local_crowding(pos, alive, radius=1.0))
    assert cr[0] == 1 and cr[2] == 0                     # cell 2 is isolated
    nut = metab.local_nutrient(jnp.array([0.0, 6.0]), supply=1.0, half_crowd=6.0)
    assert float(nut[0]) > float(nut[1])                 # crowding lowers nutrient


def test_energy_fills_with_nutrient():
    de = metab.energy_deriv(jnp.array([0.2]), jnp.array([1.0]),
                            uptake=1.5, basal_cost=0.3, growth_demand=0.0)
    assert float(de[0]) > 0                              # low energy + nutrient -> charges up


# --------------------------------------------------------------------------- #
# 3. cell cycle + growth
# --------------------------------------------------------------------------- #
def test_cycle_phase_and_checkpoint_gating():
    ph = np.asarray(cyc.cell_phase(jnp.array([0.1, 0.5, 0.8, 0.95])))
    assert list(ph) == [cyc.G1, cyc.S, cyc.G2, cyc.M]
    # small/starved cell is not ready; large/fed cell is
    r_small = float(cyc.readiness(jnp.array([0.2]), jnp.array([0.9]),
                                  size_checkpoint=1.0, energy_checkpoint=0.4)[0])
    r_big = float(cyc.readiness(jnp.array([1.6]), jnp.array([0.9]),
                                size_checkpoint=1.0, energy_checkpoint=0.4)[0])
    assert r_big > r_small


def test_growth_saturates_at_max_volume():
    dv = cyc.growth_deriv(jnp.array([2.0]), jnp.array([1.0]),
                          growth_rate=1.0, max_volume=2.0)
    assert float(dv[0]) == 0.0                            # no growth beyond max


def test_starvation_arrests_growth_vs_fed():
    fed = CellPopulationModel(CellParams(nutrient_supply=1.0, cycle_rate=0.8,
                                         size_checkpoint=1.0))
    starved = CellPopulationModel(CellParams(nutrient_supply=0.05, cycle_rate=0.8,
                                             size_checkpoint=1.0))
    st0 = seed_population(6, 64, jax.random.PRNGKey(0))
    pf = fed.simulate(st0, 0.0, 16.0, jax.random.PRNGKey(0), n_save=20).population_series()
    ps = starved.simulate(st0, 0.0, 16.0, jax.random.PRNGKey(0), n_save=20).population_series()
    assert pf[-1] > pf[0]                                 # fed proliferates
    assert pf[-1] > ps[-1]                                # starvation suppresses growth


# --------------------------------------------------------------------------- #
# 4. state machine
# --------------------------------------------------------------------------- #
def test_statemachine_necrosis_senescence_quiescence():
    cs = jnp.full((4,), sm.PROLIFERATING, dtype=jnp.int32)
    energy = jnp.array([0.05, 0.9, 0.9, 0.2])             # cell0 starved
    crowd = jnp.array([0.0, 0.0, 0.0, 0.0])
    divs = jnp.array([0, 20, 0, 0], dtype=jnp.int32)      # cell1 over division limit
    apop = jnp.zeros(4)
    out = np.asarray(sm.update_cstate(
        cs, energy, crowd, divs, apop, quiescence_energy=0.25, contact_inhibit=9.0,
        max_divisions=12, necrosis_energy=0.08, apoptosis_threshold=0.5,
    ))
    assert out[0] == NECROTIC                             # starvation
    assert out[1] == SENESCENT                            # replicative limit
    assert out[3] == QUIESCENT                            # low energy, reversible


def test_starvation_produces_necrosis_in_population():
    model = CellPopulationModel(CellParams(nutrient_supply=0.02, necrosis_energy=0.15))
    st0 = seed_population(30, 64, jax.random.PRNGKey(0))
    traj = model.simulate(st0, 0.0, 10.0, jax.random.PRNGKey(0), n_save=20)
    # cells die off under starvation
    assert traj.population_series()[-1] < traj.population_series()[0]


def test_low_division_limit_causes_senescence():
    model = CellPopulationModel(CellParams(max_divisions=2, cycle_rate=1.5,
                                           size_checkpoint=1.0))
    st0 = seed_population(4, 128, jax.random.PRNGKey(0))
    traj = model.simulate(st0, 0.0, 20.0, jax.random.PRNGKey(0), n_save=20)
    assert traj.state_counts()["senescent"][-1] > 0


# --------------------------------------------------------------------------- #
# 5. mechanics
# --------------------------------------------------------------------------- #
def test_overlapping_cells_repel():
    pos = jnp.array([[0.0, 0.0], [0.2, 0.0]])             # overlapping (<2*radius)
    alive = jnp.array([True, True])
    f = np.asarray(mech.interaction_force(pos, alive, cell_radius=0.5,
                                          adhesion_range=1.3, repulsion=2.0, adhesion=0.3))
    assert f[0, 0] < 0 and f[1, 0] > 0                    # pushed apart along x


def test_mechanics_separates_cells_in_sim():
    # two near-coincident cells, only mechanics active
    base = CellState(
        gene=jnp.full((2, 2), 0.4), volume=jnp.ones(2), cycle=jnp.zeros(2),
        divisions=jnp.zeros(2, jnp.int32), energy=jnp.ones(2),
        cstate=jnp.zeros(2, jnp.int32), ctype=jnp.zeros(2, jnp.int32),
        pos=jnp.array([[0.0, 0.0], [0.1, 0.0]]), alive=jnp.ones(2, bool),
    )
    model = CellPopulationModel(CellParams(
        cycle_rate=0.0, growth_rate=0.0, spontaneous_apoptosis=0.0,
        necrosis_energy=0.0, repulsion=3.0,
    ))
    traj = model.simulate(base, 0.0, 5.0, jax.random.PRNGKey(0), n_save=10)
    d0 = float(jnp.linalg.norm(base.pos[0] - base.pos[1]))
    df = float(jnp.linalg.norm(traj.final.pos[0] - traj.final.pos[1]))
    assert df > d0 + 0.3                                  # repulsion separated them


# --------------------------------------------------------------------------- #
# 6. integrated population
# --------------------------------------------------------------------------- #
def test_population_grows_and_capacity_bound():
    model = CellPopulationModel(CellParams(cycle_rate=1.0, size_checkpoint=1.0,
                                           nutrient_supply=1.0))
    st0 = seed_population(4, 48, jax.random.PRNGKey(0))
    traj = model.simulate(st0, 0.0, 12.0, jax.random.PRNGKey(0), n_save=30)
    pop = traj.population_series()
    assert pop[-1] > pop[0]
    assert pop.max() <= 48


def test_simulate_deterministic_given_key():
    model = CellPopulationModel(CellParams(cycle_rate=1.0))
    st0 = seed_population(6, 48, jax.random.PRNGKey(3))
    a = model.simulate(st0, 0.0, 6.0, jax.random.PRNGKey(5), n_save=20)
    b = model.simulate(st0, 0.0, 6.0, jax.random.PRNGKey(5), n_save=20)
    np.testing.assert_array_equal(np.asarray(a.alive_series), np.asarray(b.alive_series))
    np.testing.assert_array_equal(np.asarray(a.gene_series), np.asarray(b.gene_series))


def test_postmitotic_fates_turn_over_without_proliferating():
    # differentiated cells (fate 2) are post-mitotic and turn over; they must not
    # grow the population and should decline.
    spec = multi_fate(2)
    cap, m = 80, 30
    diff = jnp.tile(jnp.array([0.1, 1.2]), (m, 1))          # gene 1 dominant -> fate 2
    gene = jnp.concatenate([diff, jnp.full((cap - m, 2), 0.3)])
    grid = 24.0 * jax.random.uniform(jax.random.PRNGKey(7), (cap, 2)) - 12.0
    st = CellState(
        gene=gene, volume=jnp.ones(cap), cycle=jnp.zeros(cap),
        divisions=jnp.zeros(cap, jnp.int32), energy=jnp.ones(cap),
        cstate=jnp.zeros(cap, jnp.int32), ctype=jnp.zeros(cap, jnp.int32),
        pos=grid, alive=jnp.arange(cap) < m,
    )
    model = CellPopulationModel(CellParams(
        grn=spec, postmitotic_fate=2, turnover_rate=0.4, cycle_rate=1.2,
        necrosis_energy=0.0, spontaneous_apoptosis=0.0, repulsion=0.0,
    ))
    pop = model.simulate(st, 0.0, 10.0, jax.random.PRNGKey(0), n_save=20).population_series()
    assert pop[-1] < pop[0]                                  # turnover, no proliferation


def test_seed_population_fields():
    st = seed_population(10, 32, jax.random.PRNGKey(0))
    assert st.capacity == 32 and st.n_alive() == 10
    assert st.gene.shape == (32, 2)
    assert np.all(np.asarray(st.cstate) == sm.PROLIFERATING)
