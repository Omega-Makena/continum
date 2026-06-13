"""Cells → tissue bridge.

The tissue-scale morphological network is not hand-set; it EMERGES from the cell
population (blueprint/cellular_dynamics.md §4, A20). This module derives the
spatial contact graph from cell positions (dead cells excluded), projects a
CellState into a MorphState the morphology tooling already understands, and
computes the recoverable morphological signature over a population's history.

`contact_graph` / `cells_to_morphstate` are jit-friendly (fixed shape over the
capacity buffer). `tissue_metrics` operates post-hoc in NumPy on the live subgraph,
where variable cell count is fine.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float

from biotwin.cell.state import CellState
from biotwin.dynamics_core.morphology.graph import MorphState


def contact_graph(
    pos: Float[Array, "M k"],
    alive: Bool[Array, " M"],
    radius: float,
    *,
    sigma: float | None = None,
) -> Float[Array, "M M"]:
    """Emergent spatial contact graph over the capacity buffer.

    Edge (i,j) exists when both cells are alive and within `radius`. Weight is
    binary (sigma=None) or a Gaussian falloff exp(-d^2/2σ^2). Symmetric, zero
    diagonal, dead cells fully excluded.
    """
    pos = jnp.asarray(pos)
    alive = jnp.asarray(alive)
    m = pos.shape[0]
    diff = pos[:, None, :] - pos[None, :, :]
    d2 = jnp.sum(diff ** 2, axis=-1)                       # (M, M)
    within = d2 < (radius ** 2)
    pair_alive = alive[:, None] & alive[None, :]
    mask = within & pair_alive & ~jnp.eye(m, dtype=bool)
    if sigma is None:
        return mask.astype(jnp.float32)
    return jnp.where(mask, jnp.exp(-d2 / (2.0 * sigma ** 2)), 0.0).astype(jnp.float32)


def cells_to_morphstate(
    state: CellState,
    radius: float,
    *,
    sigma: float | None = None,
) -> MorphState:
    """Project a cell population into a tissue MorphState: nodes = cells, edges =
    spatial contacts, geometry = cell positions, node kinetics = intracellular
    gene state. The morphology metrics/recovery tooling then applies directly."""
    W = contact_graph(state.pos, state.alive, radius, sigma=sigma)
    return MorphState(W=W, X=state.pos, kin=state.gene)


def tissue_metrics(
    pos,
    alive,
    ctype,
    radius: float,
    *,
    sigma: float | None = None,
) -> dict:
    """Morphological signature of the emergent tissue over the LIVE cells:
    cell count, edges, mean degree, connected components (fragmentation), and
    fate assortativity (fraction of contacts between same-fate cells)."""
    pos = np.asarray(pos)
    alive = np.asarray(alive).astype(bool)
    ctype = np.asarray(ctype)
    live = np.where(alive)[0]
    n = int(live.size)
    if n == 0:
        return {"n_alive": 0, "edge_count": 0, "mean_degree": 0.0,
                "n_components": 0, "fate_assortativity": 0.0}

    P = pos[live]
    d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    A = (d < radius) & ~np.eye(n, dtype=bool)
    edge_count = int(A.sum() // 2)
    mean_degree = float(A.sum(axis=1).mean())

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    n_comp, _ = connected_components(csr_matrix(A), directed=False)

    cl = ctype[live]
    iu = np.triu_indices(n, 1)
    edge_pairs = A[iu]
    n_edges = int(edge_pairs.sum())
    same_fate = int(((cl[iu[0]] == cl[iu[1]]) & edge_pairs).sum())
    assort = same_fate / n_edges if n_edges > 0 else 0.0

    return {
        "n_alive": n,
        "edge_count": edge_count,
        "mean_degree": mean_degree,
        "n_components": int(n_comp),
        "fate_assortativity": float(assort),
    }


def tissue_metrics_series(traj, radius: float, *, sigma: float | None = None) -> list[dict]:
    """Emergent-tissue metrics at each saved frame of a CellTrajectory."""
    return [
        tissue_metrics(traj.pos_series[i], traj.alive_series[i],
                       traj.ctype_series[i], radius, sigma=sigma)
        for i in range(traj.ts.shape[0])
    ]
