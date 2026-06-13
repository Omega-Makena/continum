"""BioHypergraphStore — biotwin adapter over scarcity.engine.store.HypergraphStore.

Persists the morphological-network *state* (the MorphState weight matrix) in
scarcity's evolving graph store (docs/REUSE_MAP.md §3a; morphological_dynamics.md
§7). We write glue, not graph storage — capacity management, decay, indexing,
CI/stability tracking all come from scarcity unchanged.
"""

from __future__ import annotations

import numpy as np

from scarcity.engine.store import HypergraphStore

_EPS = 1e-4


class BioHypergraphStore:
    """Thin biological wrapper over HypergraphStore.

    Nodes are biological regions/compartments addressed by name; edges carry the
    morphological connection weight as the stored `effect`.
    """

    def __init__(self, **store_kwargs) -> None:
        self.store = HypergraphStore(**store_kwargs)
        self._ids: dict[str, int] = {}

    def node_id(self, name: str) -> int:
        if name not in self._ids:
            self._ids[name] = self.store.get_or_create_node(name)
        return self._ids[name]

    @staticmethod
    def default_names(n: int) -> list[str]:
        return [f"region_{i}" for i in range(n)]

    def write_morphology(
        self,
        W,
        node_names: list[str] | None = None,
        *,
        eps: float = _EPS,
        ts: int | None = None,
    ) -> int:
        """Write every edge of weight matrix W (W_ij > eps) into the store.
        Returns the resulting edge count. Symmetric W yields both directions."""
        W = np.asarray(W)
        n = W.shape[0]
        names = node_names or self.default_names(n)
        if len(names) != n:
            raise ValueError(f"node_names length {len(names)} != W dim {n}")
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                w = float(W[i, j])
                if w > eps:
                    self.store.upsert_edge(
                        self.node_id(names[i]), self.node_id(names[j]),
                        effect=w, ci_lo=w * 0.9, ci_hi=w * 1.1, stability=1.0, ts=ts,
                    )
        return self.store.get_edge_count()

    def read_adjacency(
        self,
        n: int,
        node_names: list[str] | None = None,
        *,
        default: float = 0.0,
    ) -> np.ndarray:
        """Reconstruct the (n, n) weight matrix from stored edges."""
        names = node_names or self.default_names(n)
        ids = [self.node_id(nm) for nm in names]
        A = np.full((n, n), default, dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                edge = self.store.get_edge(ids[i], ids[j])
                if edge is not None:
                    A[i, j] = edge.weight
        return A

    def edge_count(self) -> int:
        return self.store.get_edge_count()

    def snapshot(self, include_regimes: bool = True) -> dict:
        return self.store.snapshot(include_regimes=include_regimes)
