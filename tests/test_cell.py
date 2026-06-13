"""Tests for the cellular simulation foundation (cells up).

Verifies: GRN fate readout; progenitors differentiate into both fates via the
bistable toggle switch; proliferation grows the population and death shrinks it;
the fixed-capacity buffer is never exceeded; determinism; masked dead slots.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biotwin.cell import (
    FATE_A,
    FATE_B,
    PROGENITOR,
    CellParams,
    CellPopulationModel,
    cell_type,
    seed_population,
)


# --------------------------------------------------------------------------- #
# GRN readout + seeding
# --------------------------------------------------------------------------- #
def test_cell_type_readout():
    g = jnp.array([[1.0, 0.1], [0.1, 1.0], [0.5, 0.5]])
    ct = np.asarray(cell_type(g, margin=0.15))
    assert ct[0] == FATE_A
    assert ct[1] == FATE_B
    assert ct[2] == PROGENITOR


def test_seed_population_alive_count():
    st = seed_population(10, 64, jax.random.PRNGKey(0))
    assert st.capacity == 64
    assert st.n_alive() == 10
    assert np.all(np.asarray(st.ctype) == PROGENITOR)


# --------------------------------------------------------------------------- #
# differentiation (GRN only; division/death off)
# --------------------------------------------------------------------------- #
def test_progenitors_differentiate_into_both_fates():
    params = CellParams(sigma=0.1, div_rate=0.0, death_rate=0.0)
    model = CellPopulationModel(params)
    st0 = seed_population(40, 64, jax.random.PRNGKey(1))
    traj = model.simulate(st0, 0.0, 20.0, jax.random.PRNGKey(2), n_save=50)

    fates = traj.fate_counts()
    diff_frac = fates["differentiated"][-1] / 40
    assert diff_frac > 0.6                         # most cells committed to a fate
    assert fates["A"][-1] > 0 and fates["B"][-1] > 0   # both fates emerge
    # population conserved (no division/death)
    assert traj.population_series()[-1] == 40


# --------------------------------------------------------------------------- #
# proliferation + death
# --------------------------------------------------------------------------- #
def test_proliferation_grows_population():
    params = CellParams(div_rate=3.0, cycle_time=0.2, death_rate=0.0)
    model = CellPopulationModel(params)
    st0 = seed_population(4, 64, jax.random.PRNGKey(0))
    traj = model.simulate(st0, 0.0, 8.0, jax.random.PRNGKey(0), n_save=40)
    pop = traj.population_series()
    assert pop[-1] > pop[0]                         # grew
    assert pop.max() <= 64                          # capacity never exceeded


def test_apoptosis_shrinks_population():
    params = CellParams(div_rate=0.0, death_rate=2.0)
    model = CellPopulationModel(params)
    st0 = seed_population(50, 64, jax.random.PRNGKey(0))
    traj = model.simulate(st0, 0.0, 4.0, jax.random.PRNGKey(0), n_save=30)
    pop = traj.population_series()
    assert pop[-1] < pop[0]                         # shrank


def test_capacity_is_hard_bound():
    # aggressive division must still never exceed capacity
    params = CellParams(div_rate=8.0, cycle_time=0.05, death_rate=0.0)
    model = CellPopulationModel(params)
    st0 = seed_population(20, 32, jax.random.PRNGKey(0))
    traj = model.simulate(st0, 0.0, 10.0, jax.random.PRNGKey(0), n_save=40)
    assert traj.population_series().max() <= 32
    assert int(jnp.sum(traj.final.alive)) <= 32


# --------------------------------------------------------------------------- #
# determinism
# --------------------------------------------------------------------------- #
def test_simulate_deterministic_given_key():
    model = CellPopulationModel(CellParams(div_rate=1.5, cycle_time=0.3))
    st0 = seed_population(8, 48, jax.random.PRNGKey(3))
    a = model.simulate(st0, 0.0, 6.0, jax.random.PRNGKey(5), n_save=30)
    b = model.simulate(st0, 0.0, 6.0, jax.random.PRNGKey(5), n_save=30)
    np.testing.assert_array_equal(np.asarray(a.alive_series), np.asarray(b.alive_series))
    np.testing.assert_array_equal(np.asarray(a.ctype_series), np.asarray(b.ctype_series))
