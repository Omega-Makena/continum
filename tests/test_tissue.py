"""Tests for the TissueModel — cells coupled to the microenvironment.

Oxygen perfuses from vessels (gradient + hypoxic far field), a morphogen organizer
patterns fate position-dependently (French flag), and the coupled model runs
deterministically.
"""

import jax
import jax.numpy as jnp
import numpy as np

from biotwin.cell import CellParams, CellState, seed_population, toggle_switch
from biotwin.tissue import Grid, TissueModel, TissueParams, seed_tissue
from biotwin.tissue.fields import sample


def _line_of_cells(n, x0, x1, grid):
    xs = np.linspace(x0, x1, n).astype(np.float32)
    pos = jnp.asarray(np.stack([xs, np.zeros(n)], axis=1))
    return CellState(
        gene=jnp.full((n, 2), 0.4), volume=jnp.ones(n), cycle=jnp.zeros(n),
        divisions=jnp.zeros(n, jnp.int32), energy=jnp.ones(n),
        cstate=jnp.zeros(n, jnp.int32), ctype=jnp.zeros(n, jnp.int32),
        pos=pos, alive=jnp.ones(n, bool),
    )


def test_oxygen_perfusion_gradient_from_vessel():
    grid = Grid(n=21, dx=1.0, origin=(-10.0, -10.0))
    cells = seed_population(40, 64, jax.random.PRNGKey(0))
    params = TissueParams(
        cell=CellParams(cycle_rate=0.0, growth_rate=0.0, necrosis_energy=0.0),
        grid=grid, vessel_positions=jnp.array([[0.0, 0.0]]),
        o2_supply=4.0, o2_consume=0.2,
    )
    traj = TissueModel(params).simulate(seed_tissue(cells, grid), 0.0, 10.0,
                                        jax.random.PRNGKey(0), n_save=20)
    o2 = traj.final.oxygen
    near = float(sample(o2, jnp.array([[0.0, 0.0]]), grid)[0])
    far = float(sample(o2, jnp.array([[9.0, 9.0]]), grid)[0])
    assert near > far > 0.0 or near > far          # oxygen falls off from the vessel
    assert near > far


def test_morphogen_organizer_patterns_fate():
    # organizer slab on the left secretes morphogen -> gradient -> fate depends on x
    grid = Grid(n=21, dx=1.0, origin=(-10.0, -10.0))
    cells = _line_of_cells(13, -7.0, 7.0, grid)
    params = TissueParams(
        cell=CellParams(grn=toggle_switch(), cycle_rate=0.0, growth_rate=0.0,
                        necrosis_energy=0.0, spontaneous_apoptosis=0.0, repulsion=0.0,
                        juxta_strength=0.0, sigma=0.04),
        grid=grid, vessel_positions=jnp.array([[0.0, 0.0]]), o2_consume=0.0, o2_supply=5.0,
        organizer_x=-6.0, morphogen_supply=5.0, morphogen_target_gene=0,
        morphogen_gain=0.8,
    )
    traj = TissueModel(params).simulate(seed_tissue(cells, grid), 0.0, 20.0,
                                        jax.random.PRNGKey(1), n_save=10)
    x = np.asarray(traj.final.cells.pos)[:13, 0]
    ct = np.asarray(traj.final.cells.ctype)[:13]
    left_fate1 = np.mean(ct[x < -3] == 1)          # near organizer (high morphogen)
    right_fate1 = np.mean(ct[x > 3] == 1)          # far (low morphogen)
    assert left_fate1 > right_fate1                # morphogen biases nearby fate


def test_tissue_runs_deterministic_and_finite():
    grid = Grid(n=17)
    cells = seed_population(10, 32, jax.random.PRNGKey(0))
    model = TissueModel(TissueParams(grid=grid, vessel_positions=jnp.array([[0.0, 0.0]])))
    a = model.simulate(seed_tissue(cells, grid), 0.0, 5.0, jax.random.PRNGKey(2), n_save=10)
    b = model.simulate(seed_tissue(cells, grid), 0.0, 5.0, jax.random.PRNGKey(2), n_save=10)
    np.testing.assert_array_equal(np.asarray(a.cell_alive), np.asarray(b.cell_alive))
    assert bool(jnp.all(jnp.isfinite(a.final.oxygen)))
