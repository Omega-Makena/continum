"""Morphology ↔ scarcity wiring tests.

(1) BioHypergraphStore round-trips a morphological weight matrix through
scarcity's HypergraphStore. (2) MorphologyRecovery recovers planted node-coupling
structure from simulated node time series via scarcity's OnlineDiscoveryEngine —
closing the "morphology is recoverable form" loop (organizational_identity.md).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from biotwin.core.storage import BioHypergraphStore
from biotwin.dynamics_core.morphology import MorphologyModel, MorphParams, MorphState
from biotwin.dynamics_core.sde.terms import TwoScaleParams
from biotwin.recovery import MorphologyRecovery


# --------------------------------------------------------------------------- #
# (1) store round-trip
# --------------------------------------------------------------------------- #
def test_biohypergraph_roundtrip_pattern():
    W = np.array(
        [[0.0, 1.5, 0.0, 0.0],
         [1.5, 0.0, 0.8, 0.0],
         [0.0, 0.8, 0.0, 0.0],
         [0.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    store = BioHypergraphStore()
    store.write_morphology(W)
    A = store.read_adjacency(4)

    # binary topology round-trips exactly (the recoverable form)
    np.testing.assert_array_equal(A > 1e-4, W > 1e-4)
    # weights round-trip on first write (new edges store effect directly)
    assert A[0, 1] == pytest.approx(1.5, abs=1e-5)
    assert A[1, 2] == pytest.approx(0.8, abs=1e-5)
    assert store.edge_count() == 4           # 2 undirected edges (0-1, 1-2), both directions


def test_biohypergraph_named_nodes_and_isolated():
    W = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    store = BioHypergraphStore()
    store.write_morphology(W, node_names=["hippocampus", "amygdala"])
    A = store.read_adjacency(2, node_names=["hippocampus", "amygdala"])
    assert A[0, 1] == pytest.approx(1.0, abs=1e-5)


# --------------------------------------------------------------------------- #
# (2) morphological recovery through the discovery engine
# --------------------------------------------------------------------------- #
def _planted_block_state() -> MorphState:
    """6 nodes: clique A={0,1,2} strongly connected; B={3,4,5} isolated."""
    n = 6
    W = np.zeros((n, n), dtype=np.float32)
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        W[i, j] = W[j, i] = 2.0
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    X = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32)
    kin = np.zeros((n, 2), dtype=np.float32)
    return MorphState(W=jnp.asarray(W), X=jnp.asarray(X), kin=jnp.asarray(kin))


def _recovery_setup():
    # Fixed topology (no plasticity/pruning/atrophy/jumps); pure noise-driven OU
    # with strong graph transport so connected nodes synchronise.
    params = MorphParams(
        node=TwoScaleParams(mu_fast=0.0, k_fast=1.0, up_gain=0.0, down_gain=0.0,
                            mu_slow=0.0, k_slow=0.05),
        transport=0.6, node_sigma=0.5,
        hebb=0.0, decay=0.0, prune_rate=0.0, atrophy=0.0, lam_base=0.0,
    )
    model = MorphologyModel(params)
    traj = model.simulate(_planted_block_state(), 0.0, 50.0,
                          jax.random.PRNGKey(0), n_save=500, dt=0.05)
    fast = np.asarray(traj.kin_series[:, :, 0])     # (500, 6) node fast-states
    return fast


CONNECTED = [(0, 1), (0, 2), (1, 2)]
UNCONNECTED = [(3, 4), (3, 5), (4, 5), (0, 3), (1, 4), (2, 5)]


def test_planted_structure_is_present_in_data():
    """Precondition: connected nodes co-vary far more than unconnected ones —
    confirms the morphology model produces recoverable structure."""
    fast = _recovery_setup()
    corr = np.corrcoef(fast.T)
    conn = np.mean([abs(corr[i, j]) for i, j in CONNECTED])
    unconn = np.mean([abs(corr[i, j]) for i, j in UNCONNECTED])
    assert conn > unconn + 0.2


def test_recovery_separates_connected_from_unconnected():
    fast = _recovery_setup()
    rec = MorphologyRecovery([f"n{i}" for i in range(6)])
    rec.feed(fast)
    edges = rec.recovered_edges()
    assert len(edges) > 0                                  # engine recovered structure
    conn = rec.mean_confidence(CONNECTED)
    unconn = rec.mean_confidence(UNCONNECTED)
    assert conn > unconn                                   # form is recovered
