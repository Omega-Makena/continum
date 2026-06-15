"""Tests for the organ framework + endocrine organ exemplar.

An organ couples an afferent blood signal to an efferent secreted function. The
endocrine organ shows a dose-response: more blood signal -> more secretion.
"""

import jax
import jax.numpy as jnp
import numpy as np

from biotwin.cell import CellParams, CellState, toggle_switch
from biotwin.organ import OrganModel, OrganParams
from biotwin.tissue import Grid


def _spread_cells(side=5, spacing=2.0):
    xs, ys = np.meshgrid(np.linspace(-4, 4, side), np.linspace(-4, 4, side))
    pos = jnp.asarray(np.stack([xs.ravel(), ys.ravel()], axis=1), jnp.float32)
    n = pos.shape[0]
    return CellState(
        gene=jnp.full((n, 2), 0.3), volume=jnp.ones(n), cycle=jnp.zeros(n),
        divisions=jnp.zeros(n, jnp.int32), energy=jnp.ones(n),
        cstate=jnp.zeros(n, jnp.int32), ctype=jnp.zeros(n, jnp.int32),
        pos=pos, alive=jnp.ones(n, bool),
    )


def _organ():
    grid = Grid(n=21, dx=1.0, origin=(-10.0, -10.0))
    return OrganModel(OrganParams(
        cell=CellParams(grn=toggle_switch(), cycle_rate=0.0, growth_rate=0.0,
                        necrosis_energy=0.0, spontaneous_apoptosis=0.0,
                        apoptosis_crowd_threshold=1e6, repulsion=0.0, sigma=0.02),
        grid=grid, vessel_positions=jnp.array([[0.0, 0.0]]), o2_supply=5.0,
        input_target_gene=0, input_gain=1.0, secretion_gene=0, secretion_rate=1.0,
    ))


def test_endocrine_dose_response():
    model = _organ()
    cells = _spread_cells()
    key = jax.random.PRNGKey(0)
    low = model.simulate(cells, 0.2, 0.0, 10.0, key).steady_output()
    high = model.simulate(cells, 1.2, 0.0, 10.0, key).steady_output()
    assert high > low > 0.0                     # more blood signal -> more secretion


def test_organ_population_survives_perfused():
    model = _organ()
    traj = model.simulate(_spread_cells(), 0.6, 0.0, 8.0, jax.random.PRNGKey(1))
    assert traj.population[-1] == traj.population[0]   # well-perfused -> all survive


def test_organ_deterministic():
    model = _organ()
    cells = _spread_cells()
    a = model.simulate(cells, 0.5, 0.0, 6.0, jax.random.PRNGKey(2))
    b = model.simulate(cells, 0.5, 0.0, 6.0, jax.random.PRNGKey(2))
    np.testing.assert_allclose(a.output, b.output)
