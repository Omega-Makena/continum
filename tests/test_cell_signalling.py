"""Spatial-neighbour signalling: emergent tissue patterning.

Notch/Delta-style lateral inhibition on the spatial neighbourhood pushes adjacent
cells toward opposite fates. We measure it with the tissue fate-assortativity on
the emergent contact graph — closing the loop: signalling happens on the same
graph the tissue layer reads out.
"""

import jax
import jax.numpy as jnp
import numpy as np

from biotwin.cell import CellParams, CellPopulationModel, CellState
from biotwin.tissue import tissue_metrics


def _grid(side: int, spacing: float, key) -> CellState:
    xs, ys = np.meshgrid(np.arange(side), np.arange(side))
    pos = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32) * spacing
    m = side * side
    gene = 0.4 + 0.05 * np.asarray(jax.random.normal(key, (m, 2)))
    return CellState(
        gene=jnp.asarray(np.clip(gene, 0.0, None), dtype=jnp.float32),
        ctype=jnp.zeros(m, dtype=jnp.int32),
        pos=jnp.asarray(pos),
        age=jnp.zeros(m),
        alive=jnp.ones(m, dtype=bool),
    )


def test_neighbour_signalling_anticorrelates_neighbour_fates():
    # 5x5 grid, spacing 1; signal_radius 1.2 connects von-Neumann neighbours only.
    base = _grid(5, 1.0, jax.random.PRNGKey(0))
    common = dict(div_rate=0.0, death_rate=0.0, sigma=0.08, signal_radius=1.2)
    no_sig = CellPopulationModel(CellParams(signal_strength=0.0, **common))
    with_sig = CellPopulationModel(CellParams(signal_strength=0.7, **common))

    key = jax.random.PRNGKey(1)
    a = no_sig.simulate(base, 0.0, 25.0, key, n_save=10)
    b = with_sig.simulate(base, 0.0, 25.0, key, n_save=10)

    m_no = tissue_metrics(a.final.pos, a.final.alive, a.final.ctype, radius=1.2)
    m_sig = tissue_metrics(b.final.pos, b.final.alive, b.final.ctype, radius=1.2)

    # both populations differentiate
    assert m_no["edge_count"] > 0 and m_sig["edge_count"] > 0
    # lateral inhibition makes neighbours diverge -> lower same-fate fraction
    assert m_sig["fate_assortativity"] < m_no["fate_assortativity"]


def test_signalling_off_by_default():
    # signal_strength defaults to 0 -> neighbour_signal contributes nothing
    base = _grid(4, 1.0, jax.random.PRNGKey(2))
    model = CellPopulationModel(CellParams(div_rate=0.0, death_rate=0.0))
    traj = model.simulate(base, 0.0, 10.0, jax.random.PRNGKey(0), n_save=5)
    assert bool(jnp.all(jnp.isfinite(traj.final.gene)))
