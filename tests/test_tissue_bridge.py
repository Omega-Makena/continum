"""Tests for the cells -> tissue bridge.

Verifies the tissue morphological network EMERGES from cells: the spatial contact
graph reflects cell clusters, dead cells are excluded, a cell population projects
to a MorphState the morphology tooling understands, and as a population
proliferates into clonal patches the emergent tissue graph grows.
"""

import jax
import jax.numpy as jnp
import numpy as np

from biotwin.cell import (
    CellParams,
    CellPopulationModel,
    CellState,
    seed_population,
)
from biotwin.dynamics_core.morphology.graph import algebraic_connectivity
from biotwin.tissue import (
    cells_to_morphstate,
    contact_graph,
    tissue_metrics,
    tissue_metrics_series,
)


def _state(pos, alive=None, ctype=None) -> CellState:
    pos = jnp.asarray(pos, dtype=jnp.float32)
    m = pos.shape[0]
    return CellState(
        gene=jnp.ones((m, 2), dtype=jnp.float32),
        volume=jnp.ones(m), cycle=jnp.zeros(m),
        divisions=jnp.zeros(m, jnp.int32), energy=jnp.ones(m),
        cstate=jnp.zeros(m, jnp.int32),
        ctype=jnp.zeros(m, dtype=jnp.int32) if ctype is None else jnp.asarray(ctype, jnp.int32),
        pos=pos,
        alive=jnp.ones(m, dtype=bool) if alive is None else jnp.asarray(alive, bool),
    )


TWO_CLUSTERS = [[-3.0, 0.0], [-3.2, 0.1], [-2.9, -0.1],
                [3.0, 0.0], [3.1, 0.1], [2.9, -0.1]]


# --------------------------------------------------------------------------- #
# emergent contact graph
# --------------------------------------------------------------------------- #
def test_contact_graph_two_clusters():
    st = _state(TWO_CLUSTERS)
    W = np.asarray(contact_graph(st.pos, st.alive, radius=1.0))
    assert np.allclose(W, W.T)                       # symmetric
    assert np.allclose(np.diag(W), 0.0)              # no self-loops
    # within-cluster connected, no cross-cluster edges
    assert W[0, 1] > 0 and W[3, 5] > 0
    assert W[0, 3] == 0 and W[2, 4] == 0


def test_tissue_metrics_two_components():
    st = _state(TWO_CLUSTERS)
    m = tissue_metrics(st.pos, st.alive, st.ctype, radius=1.0)
    assert m["n_alive"] == 6
    assert m["edge_count"] == 6                      # two triangles
    assert m["n_components"] == 2


def test_dead_cells_excluded():
    alive = [True, True, True, True, True, False]    # kill one cell in cluster B
    st = _state(TWO_CLUSTERS, alive=alive)
    W = np.asarray(contact_graph(st.pos, st.alive, radius=1.0))
    assert np.all(W[5] == 0) and np.all(W[:, 5] == 0)   # dead cell isolated
    m = tissue_metrics(st.pos, st.alive, st.ctype, radius=1.0)
    assert m["n_alive"] == 5
    assert m["edge_count"] == 4                      # triangle + single edge


# --------------------------------------------------------------------------- #
# projection to MorphState
# --------------------------------------------------------------------------- #
def test_cells_to_morphstate_projection():
    st = _state(TWO_CLUSTERS, ctype=[1, 1, 1, 2, 2, 2])
    ms = cells_to_morphstate(st, radius=1.0)
    np.testing.assert_array_equal(np.asarray(ms.X), np.asarray(st.pos))
    np.testing.assert_array_equal(np.asarray(ms.kin), np.asarray(st.gene))
    np.testing.assert_array_equal(
        np.asarray(ms.W), np.asarray(contact_graph(st.pos, st.alive, 1.0))
    )
    # the morphology metric tooling applies to the emergent graph
    assert algebraic_connectivity(ms.W) >= 0.0


def test_fate_assortativity_of_separated_fates():
    # clusters are pure-fate -> all contacts are same-fate -> assortativity 1
    st = _state(TWO_CLUSTERS, ctype=[1, 1, 1, 2, 2, 2])
    m = tissue_metrics(st.pos, st.alive, st.ctype, radius=1.0)
    assert m["fate_assortativity"] == 1.0


# --------------------------------------------------------------------------- #
# emergence over a growing population
# --------------------------------------------------------------------------- #
def test_emergent_tissue_grows_with_population():
    model = CellPopulationModel(
        CellParams(cycle_rate=1.2, size_checkpoint=1.0, nutrient_supply=1.0,
                   necrosis_energy=0.0, pos_jitter=0.15)
    )
    st0 = seed_population(3, 64, jax.random.PRNGKey(0))
    traj = model.simulate(st0, 0.0, 14.0, jax.random.PRNGKey(0), n_save=40)
    series = tissue_metrics_series(traj, radius=1.4)   # ~ cell mechanical spacing

    pop0, popf = series[0]["n_alive"], series[-1]["n_alive"]
    e0, ef = series[0]["edge_count"], series[-1]["edge_count"]
    assert popf > pop0                               # population grew
    assert ef > e0 and ef > 0                        # emergent tissue graph grew
    assert len(series) == 40
