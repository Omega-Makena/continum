"""Tests for the morphological network layer (Phase-0 morphological toy, §8).

Verifies the coevolving spatial-graph behaves: shapes/finiteness/symmetry,
determinism, pruning fragments the network (edge count + algebraic connectivity
fall), Hebbian coactivity grows weights, damage drives geometric atrophy, and the
metric sanity ordering (complete > ring).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biotwin.dynamics_core.morphology import (
    MorphologyModel,
    MorphParams,
    algebraic_connectivity,
    complete_graph,
    edge_count,
    ring_graph,
)
from biotwin.dynamics_core.sde.terms import TwoScaleParams


# --------------------------------------------------------------------------- #
# metric sanity
# --------------------------------------------------------------------------- #
def test_algebraic_connectivity_ordering():
    # complete graph is more integrated than a ring of the same size
    ac_complete = algebraic_connectivity(complete_graph(6).W)
    ac_ring = algebraic_connectivity(ring_graph(6).W)
    assert ac_complete > ac_ring > 0.0


def test_edge_count_constructors():
    assert edge_count(complete_graph(6).W) == 15.0   # 6*5/2
    assert edge_count(ring_graph(6).W) == 6.0         # ring of 6


# --------------------------------------------------------------------------- #
# integration basics
# --------------------------------------------------------------------------- #
def test_simulate_shapes_finite_symmetric():
    model = MorphologyModel()
    st0 = ring_graph(8)
    traj = model.simulate(st0, 0.0, 5.0, jax.random.PRNGKey(0), n_save=40)
    assert traj.W_series.shape == (40, 8, 8)
    assert traj.kin_series.shape == (40, 8, 2)
    assert bool(jnp.all(jnp.isfinite(traj.W_series)))
    Wf = traj.final.W
    np.testing.assert_allclose(np.asarray(Wf), np.asarray(Wf.T), atol=1e-5)  # symmetric
    assert float(jnp.min(Wf)) >= 0.0                                          # non-negative
    assert float(jnp.max(jnp.abs(jnp.diag(Wf)))) < 1e-6                       # no self-loops


def test_simulate_deterministic_given_key():
    model = MorphologyModel()
    a = model.simulate(ring_graph(6), 0.0, 4.0, jax.random.PRNGKey(2), n_save=30)
    b = model.simulate(ring_graph(6), 0.0, 4.0, jax.random.PRNGKey(2), n_save=30)
    np.testing.assert_allclose(np.asarray(a.W_series), np.asarray(b.W_series))


# --------------------------------------------------------------------------- #
# dynamics OF the network
# --------------------------------------------------------------------------- #
def test_pruning_fragments_network():
    """No drive + decay + pruning -> weights fall below threshold and get pruned,
    so edge count and algebraic connectivity both drop."""
    params = MorphParams(
        node=TwoScaleParams(mu_fast=0.0, mu_slow=0.0, sigma_fast=0.0, sigma_slow=0.0),
        hebb=0.0, decay=0.8, prune_thresh=0.3, prune_rate=6.0,
        node_sigma=0.0, lam_base=0.0,
    )
    model = MorphologyModel(params)
    st0 = complete_graph(6, weight=1.0)
    traj = model.simulate(st0, 0.0, 6.0, jax.random.PRNGKey(0), n_save=40)
    ec = traj.edge_count_series()
    ac = traj.algebraic_connectivity_series()
    assert ec[-1] < ec[0]                       # edges pruned away
    assert ac[-1] < ac[0]                       # integration collapses
    assert ec[-1] <= 10                         # substantially sparser than 15


def test_coactivity_grows_weights():
    """Positive fast set-point -> coactive nodes -> Hebbian potentiation raises
    total edge weight (no pruning)."""
    params = MorphParams(
        node=TwoScaleParams(mu_fast=1.0, k_fast=2.0, sigma_fast=0.0, sigma_slow=0.0),
        hebb=0.8, decay=0.1, prune_thresh=0.0, prune_rate=0.0,
        node_sigma=0.0, lam_base=0.0, w_max=3.0,
    )
    model = MorphologyModel(params)
    st0 = ring_graph(6, weight=0.5)
    traj = model.simulate(st0, 0.0, 6.0, jax.random.PRNGKey(0), n_save=40)
    tw = traj.total_weight_series()
    assert tw[-1] > tw[0] * 1.5                 # weights clearly grew


def test_damage_drives_atrophy():
    """Rising slow-state damage shrinks node coordinates toward the origin."""
    params = MorphParams(
        node=TwoScaleParams(mu_fast=1.0, k_fast=2.0, up_gain=0.1, sigma_fast=0.0,
                            sigma_slow=0.0),
        hebb=0.0, decay=0.1, prune_thresh=0.0, prune_rate=0.0,
        node_sigma=0.0, lam_base=0.0, atrophy=0.3,
    )
    model = MorphologyModel(params)
    st0 = ring_graph(6, radius=1.0)
    r0 = float(jnp.mean(jnp.linalg.norm(st0.X, axis=1)))
    traj = model.simulate(st0, 0.0, 12.0, jax.random.PRNGKey(0), n_save=30)
    rf = float(jnp.mean(jnp.linalg.norm(traj.final.X, axis=1)))
    assert rf < r0 * 0.9                         # measurable atrophy
