"""Hybrid spatial-graph morphological state + parameters + metrics.

The morphological state M(t) = (V, X, E/W, node-kinetics):
  - W : (N, N) symmetric edge weights (adjacency implied by W > eps) — topology
  - X : (N, k) node coordinates — geometry (morphogenesis / atrophy)
  - kin : (N, 2) per-node kinetic state (x_fast, x_slow) — the SDE substrate per node

The recoverable per-patient signature is the set of *morphological metrics* of W
(degree, edge count, algebraic connectivity) — form, not magnitude
(blueprint/morphological_dynamics.md §6).
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from ..sde.terms import TwoScaleParams


class MorphState(eqx.Module):
    """Spatial-graph state; a JAX pytree so it can be a lax.scan carry."""

    W: Float[Array, "N N"]      # symmetric edge weights (>= 0), zero diagonal
    X: Float[Array, "N k"]      # node coordinates
    kin: Float[Array, "N 2"]    # per-node kinetic state

    @property
    def n_nodes(self) -> int:
        return self.W.shape[0]


class MorphParams(eqx.Module):
    """Parameters of the coevolving morphological network."""

    node: TwoScaleParams = TwoScaleParams()
    # dynamics ON the network
    transport: float = 0.15      # graph-Laplacian diffusion coefficient
    node_sigma: float = 0.15     # per-node kinetic noise
    lam_base: float = 0.05       # per-node flare hazard baseline
    lam_slope: float = 0.3
    lam_max: float = 3.0
    jump_fast: float = 1.0
    jump_slow: float = 0.25
    # dynamics OF the network
    hebb: float = 0.6            # Hebbian potentiation rate (coactivity -> weight)
    decay: float = 0.15          # weight decay rate
    w_max: float = 2.0           # weight ceiling
    prune_thresh: float = 0.08   # weights below this are pruning-eligible
    prune_rate: float = 4.0      # pruning hazard scale (1/time)
    atrophy: float = 0.05        # geometry shrink rate per unit damage (x_slow)


# --------------------------------------------------------------------------- #
# constructors
# --------------------------------------------------------------------------- #
def ring_graph(n: int, *, weight: float = 1.0, radius: float = 1.0) -> MorphState:
    """A ring lattice (each node linked to its 2 neighbours), nodes on a circle.
    A clean topology for testing pruning/plasticity against a known baseline."""
    W = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in (i - 1, i + 1):
            W[i, j % n] = weight
    np.fill_diagonal(W, 0.0)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    X = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1).astype(np.float32)
    kin = np.zeros((n, 2), dtype=np.float32)
    return MorphState(W=jnp.asarray(W), X=jnp.asarray(X), kin=jnp.asarray(kin))


def complete_graph(n: int, *, weight: float = 1.0, radius: float = 1.0) -> MorphState:
    """Fully connected graph (dense W) — used to test that pruning sparsifies."""
    W = np.full((n, n), weight, dtype=np.float32)
    np.fill_diagonal(W, 0.0)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    X = np.stack([radius * np.cos(angles), radius * np.sin(angles)], axis=1).astype(np.float32)
    kin = np.zeros((n, 2), dtype=np.float32)
    return MorphState(W=jnp.asarray(W), X=jnp.asarray(X), kin=jnp.asarray(kin))


# --------------------------------------------------------------------------- #
# morphological metrics (the recoverable signature)
# --------------------------------------------------------------------------- #
_EPS = 1e-4


def edge_count(W: Float[Array, "N N"], eps: float = _EPS) -> float:
    """Number of undirected edges (W symmetric)."""
    return float((jnp.sum(eps < W)) / 2.0)


def total_weight(W: Float[Array, "N N"]) -> float:
    return float(jnp.sum(W) / 2.0)


def weighted_degree(W: Float[Array, "N N"]) -> np.ndarray:
    return np.asarray(jnp.sum(W, axis=1))


def mean_degree(W: Float[Array, "N N"], eps: float = _EPS) -> float:
    return float(jnp.mean(jnp.sum(eps < W, axis=1)))


def algebraic_connectivity(W: Float[Array, "N N"]) -> float:
    """Fiedler value: 2nd-smallest eigenvalue of the graph Laplacian. Measures
    integration/robustness — drops toward 0 as the network fragments (pruning).
    A canonical morphological-network metric."""
    deg = jnp.sum(W, axis=1)
    L = jnp.diag(deg) - W
    evals = jnp.linalg.eigvalsh((L + L.T) / 2.0)
    evals = jnp.sort(evals)
    return float(evals[1]) if W.shape[0] > 1 else 0.0
