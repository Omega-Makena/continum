"""Tests for the organ framework + endocrine organ exemplar.

An organ couples an afferent blood signal to an efferent secreted function. The
endocrine organ shows a dose-response: more blood signal -> more secretion.
"""

import jax
import jax.numpy as jnp
import numpy as np

from biotwin.cell import CellParams, CellState, toggle_switch
from biotwin.organ import ContractileOrgan, ContractileParams, OrganModel, OrganParams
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


# --------------------------------------------------------------------------- #
# contractile organ (heart-like biomechanics)
# --------------------------------------------------------------------------- #
def test_contractile_organ_pumps():
    organ = ContractileOrgan(ContractileParams(contractility=0.4, frequency=1.0))
    traj = organ.simulate(0.0, 4.0, n_save=200)
    assert traj.ejection_fraction() > 0.2          # the chamber visibly pumps
    assert traj.stroke_volume() > 0.0


def test_no_contractility_no_pumping():
    organ = ContractileOrgan(ContractileParams(contractility=0.0, frequency=1.0))
    traj = organ.simulate(0.0, 4.0, n_save=200)
    assert traj.ejection_fraction() < 0.05         # no active tension -> static


def test_higher_contractility_higher_ejection():
    ef_lo = ContractileOrgan(ContractileParams(contractility=0.2)).simulate(0.0, 4.0).ejection_fraction()
    ef_hi = ContractileOrgan(ContractileParams(contractility=0.5)).simulate(0.0, 4.0).ejection_fraction()
    assert ef_hi > ef_lo


def test_contractile_deterministic():
    organ = ContractileOrgan(ContractileParams())
    a = organ.simulate(0.0, 3.0, n_save=100)
    b = organ.simulate(0.0, 3.0, n_save=100)
    np.testing.assert_allclose(a.area, b.area)


# --------------------------------------------------------------------------- #
# musculoskeletal organ (joint + agonist/antagonist Hill muscles)
# --------------------------------------------------------------------------- #
import jax.numpy as _jnp  # noqa: E402
from biotwin.organ import JointOrgan, JointParams, JointState  # noqa: E402
from biotwin.organ import force_length, force_velocity  # noqa: E402


def test_hill_muscle_relations():
    assert float(force_length(_jnp.asarray(1.0), 0.5)) == 1.0
    assert float(force_length(_jnp.asarray(1.4), 0.5)) < 1.0
    fv0 = float(force_velocity(_jnp.asarray(0.0), 0.5))
    assert abs(fv0 - 1.0) < 1e-5
    assert float(force_velocity(_jnp.asarray(-0.25), 0.5)) < fv0   # shortening weakens
    assert float(force_velocity(_jnp.asarray(0.25), 0.5)) > fv0    # lengthening strengthens


def test_flexor_flexes_extensor_extends():
    joint = JointOrgan()
    flex = joint.simulate(0.8, 0.0, 0.0, 6.0)
    ext = joint.simulate(0.0, 0.8, 0.0, 6.0)
    assert float(flex.final.theta) > 0.1          # flexor -> positive angle
    assert float(ext.final.theta) < -0.1          # extensor -> negative angle


def test_agonist_antagonist_balance():
    joint = JointOrgan()
    more_flex = float(joint.simulate(0.8, 0.3, 0.0, 6.0).final.theta)
    more_ext = float(joint.simulate(0.3, 0.8, 0.0, 6.0).final.theta)
    assert more_flex > more_ext                   # net drive sets the position


def test_passive_joint_settles_to_gravity_equilibrium():
    joint = JointOrgan()
    s0 = JointState(theta=_jnp.asarray(0.8), omega=_jnp.asarray(0.0),
                    act_flex=_jnp.asarray(0.0), act_ext=_jnp.asarray(0.0))
    traj = joint.simulate(0.0, 0.0, 0.0, 6.0, state0=s0)
    assert abs(float(traj.final.theta)) < 0.05    # hangs at rest


def test_joint_deterministic():
    joint = JointOrgan()
    a = joint.simulate(0.5, 0.2, 0.0, 4.0, n_save=50)
    b = joint.simulate(0.5, 0.2, 0.0, 4.0, n_save=50)
    np.testing.assert_allclose(np.asarray(a.theta), np.asarray(b.theta))
