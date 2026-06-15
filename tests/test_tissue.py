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


def test_ecm_anoikis_reduces_survival():
    # with anoikis on (cells need ECM to survive), fewer cells persist than without
    grid = Grid(n=21, dx=1.0, origin=(-10.0, -10.0))
    xs, ys = np.meshgrid(np.linspace(-6, 6, 6), np.linspace(-6, 6, 6))
    pos = jnp.asarray(np.stack([xs.ravel(), ys.ravel()], axis=1), jnp.float32)  # 36 spread cells
    n = pos.shape[0]
    cells = CellState(
        gene=jnp.full((n, 2), 0.4), volume=jnp.ones(n), cycle=jnp.zeros(n),
        divisions=jnp.zeros(n, jnp.int32), energy=jnp.ones(n),
        cstate=jnp.zeros(n, jnp.int32), ctype=jnp.zeros(n, jnp.int32),
        pos=pos, alive=jnp.ones(n, bool),
    )
    base = dict(cell=CellParams(cycle_rate=0.0, growth_rate=0.0, necrosis_energy=0.0,
                                spontaneous_apoptosis=0.0, apoptosis_crowd_threshold=1e6,
                                repulsion=0.0),
                grid=grid, vessel_positions=jnp.array([[0.0, 0.0]]), o2_supply=5.0,
                ecm_secrete=0.05, ecm_degrade=0.6)
    off = TissueModel(TissueParams(anoikis_strength=0.0, **base))
    on = TissueModel(TissueParams(anoikis_threshold=1.0, anoikis_strength=3.0, **base))
    k = jax.random.PRNGKey(1)
    p_off = off.simulate(seed_tissue(cells, grid), 0.0, 8.0, k, n_save=10).population_series()
    p_on = on.simulate(seed_tissue(cells, grid), 0.0, 8.0, k, n_save=10).population_series()
    assert p_off[-1] == n                          # no death without anoikis
    assert p_on[-1] < p_off[-1]                     # anoikis kills detached cells


def test_basement_membrane_forms_monolayer():
    # cells scattered in y are anchored by the basement membrane into a flat sheet
    grid = Grid(n=25, dx=1.0, origin=(-12.0, -12.0))
    key = jax.random.PRNGKey(0)
    pos = 12.0 * jax.random.uniform(key, (20, 2)) - 6.0          # scattered in [-6,6]^2
    n = pos.shape[0]
    cells = CellState(
        gene=jnp.full((n, 2), 0.4), volume=jnp.ones(n), cycle=jnp.zeros(n),
        divisions=jnp.zeros(n, jnp.int32), energy=jnp.ones(n),
        cstate=jnp.zeros(n, jnp.int32), ctype=jnp.zeros(n, jnp.int32),
        pos=pos, alive=jnp.ones(n, bool),
    )
    params = TissueParams(
        cell=CellParams(cycle_rate=0.0, growth_rate=0.0, necrosis_energy=0.0,
                        spontaneous_apoptosis=0.0, apoptosis_crowd_threshold=1e6,
                        repulsion=0.4, adhesion=0.0, mobility=1.0),
        grid=grid, vessel_positions=jnp.array([[0.0, 0.0]]), o2_supply=5.0, o2_consume=0.0,
        basement_y=-5.0, basement_rest_height=1.0, basement_strength=2.5,
    )
    traj = TissueModel(params).simulate(seed_tissue(cells, grid), 0.0, 12.0, key, n_save=10)
    yf = np.asarray(traj.final.cells.pos)[:n, 1]
    target = -5.0 + 1.0
    assert abs(float(np.mean(yf)) - target) < 0.6     # settled at the resting height
    assert float(np.std(yf)) < float(np.std(np.asarray(pos)[:, 1]))   # flattened into a sheet


def test_apical_basal_polarity_axis():
    from biotwin.tissue.polarity import apical_basal_axis
    axis = np.asarray(apical_basal_axis(jnp.zeros((3, 2)), membrane_normal=(0.0, 1.0)))
    assert np.allclose(axis, np.array([[0.0, 1.0]] * 3))     # apical points away from membrane


def test_tissue_runs_deterministic_and_finite():
    grid = Grid(n=17)
    cells = seed_population(10, 32, jax.random.PRNGKey(0))
    model = TissueModel(TissueParams(grid=grid, vessel_positions=jnp.array([[0.0, 0.0]])))
    a = model.simulate(seed_tissue(cells, grid), 0.0, 5.0, jax.random.PRNGKey(2), n_save=10)
    b = model.simulate(seed_tissue(cells, grid), 0.0, 5.0, jax.random.PRNGKey(2), n_save=10)
    np.testing.assert_array_equal(np.asarray(a.cell_alive), np.asarray(b.cell_alive))
    assert bool(jnp.all(jnp.isfinite(a.final.oxygen)))
