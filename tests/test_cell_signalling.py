"""Spatial-neighbour (juxtacrine) signalling: emergent tissue patterning.

Notch/Delta lateral inhibition on the spatial neighbourhood pushes adjacent cells
to opposite fates, lowering the tissue fate-assortativity on the emergent contact
graph (signalling acts on the same graph the tissue layer reads out).
"""

import jax
import jax.numpy as jnp
import numpy as np

from biotwin.cell import CellParams, CellPopulationModel, CellState
from biotwin.cell.signalling import paracrine_field
from biotwin.tissue import tissue_metrics


def _grid(side: int, spacing: float, key) -> CellState:
    xs, ys = np.meshgrid(np.arange(side), np.arange(side))
    pos = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32) * spacing
    m = side * side
    gene = np.clip(0.4 + 0.05 * np.asarray(jax.random.normal(key, (m, 2))), 0.0, None)
    return CellState(
        gene=jnp.asarray(gene, jnp.float32), volume=jnp.ones(m), cycle=jnp.zeros(m),
        divisions=jnp.zeros(m, jnp.int32), energy=jnp.ones(m),
        cstate=jnp.zeros(m, jnp.int32), ctype=jnp.zeros(m, jnp.int32),
        pos=jnp.asarray(pos), alive=jnp.ones(m, bool),
    )


# fixed positions: no division/growth/death, only GRN + signalling + (frozen) mechanics
_FIXED = dict(cycle_rate=0.0, growth_rate=0.0, spontaneous_apoptosis=0.0,
              necrosis_energy=0.0, repulsion=0.0, adhesion=0.0, sigma=0.08,
              juxta_radius=1.2)


def test_neighbour_signalling_anticorrelates_neighbour_fates():
    base = _grid(5, 1.0, jax.random.PRNGKey(0))
    no_sig = CellPopulationModel(CellParams(juxta_strength=0.0, **_FIXED))
    with_sig = CellPopulationModel(CellParams(juxta_strength=0.7, **_FIXED))

    key = jax.random.PRNGKey(1)
    a = no_sig.simulate(base, 0.0, 25.0, key, n_save=10)
    b = with_sig.simulate(base, 0.0, 25.0, key, n_save=10)

    m_no = tissue_metrics(a.final.pos, a.final.alive, a.final.ctype, radius=1.2)
    m_sig = tissue_metrics(b.final.pos, b.final.alive, b.final.ctype, radius=1.2)
    assert m_no["edge_count"] > 0 and m_sig["edge_count"] > 0
    assert m_sig["fate_assortativity"] < m_no["fate_assortativity"]


def test_paracrine_field_higher_near_secretor():
    # one secretor at origin; ligand should fall off with distance
    pos = jnp.array([[0.0, 0.0], [0.5, 0.0], [5.0, 0.0]])
    alive = jnp.array([True, True, True])
    secretion = jnp.array([1.0, 0.0, 0.0])
    field = np.asarray(paracrine_field(secretion, pos, alive, length_scale=1.0))
    assert field[1] > field[2]                  # nearer cell sees more ligand
