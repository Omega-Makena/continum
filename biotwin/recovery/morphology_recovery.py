"""Morphological-network recovery over scarcity.engine.OnlineDiscoveryEngine.

Feeds per-node kinetic time series into the streaming discovery engine and reads
back the recovered typed dependency graph — which *is* morphological-network
recovery from data (docs/REUSE_MAP.md §3a; morphological_dynamics.md §6). The
recovered topology (which nodes couple) is the recoverable *form*; magnitudes are
not the target here (organizational_identity.md).

We write only the biological mapping + edge parsing; the engine, calibration, and
hypothesis machinery are scarcity's.
"""

from __future__ import annotations

import numpy as np

from scarcity.engine import OnlineDiscoveryEngine


class MorphologyRecovery:
    """Recover node-coupling structure from a multi-node time series."""

    def __init__(self, node_names: list[str], *, use_v2: bool = False, **engine_kwargs) -> None:
        self.node_names = list(node_names)
        self._idx = {nm: i for i, nm in enumerate(self.node_names)}
        # Default to the pure-Python hypothesis path: the vectorized torch backend
        # is not initialised by initialize() and expects a separate setup.
        engine_kwargs.setdefault("vectorized", False)
        self.engine = OnlineDiscoveryEngine(**engine_kwargs)
        schema = {"fields": [{"name": nm, "type": "float"} for nm in self.node_names]}
        if use_v2:
            self.engine.initialize_v2(schema)
        else:
            self.engine.initialize(schema)

    def feed(self, series) -> int:
        """Stream a (T, N) array of node values, one row per timestep. Returns the
        number of rows processed."""
        series = np.asarray(series)
        if series.ndim != 2 or series.shape[1] != len(self.node_names):
            raise ValueError(
                f"series must be (T, {len(self.node_names)}); got {series.shape}"
            )
        for t in range(series.shape[0]):
            row = {nm: float(series[t, i]) for i, nm in enumerate(self.node_names)}
            self.engine.process_row(row)
        return int(series.shape[0])

    def recovered_edges(self) -> dict[frozenset[int], float]:
        """Map each recovered pairwise relationship to its best confidence,
        keyed by the frozenset of node indices."""
        edges: dict[frozenset[int], float] = {}
        for h in self.engine.get_knowledge_graph():
            idxs = [self._idx[v] for v in h.get("variables", []) if v in self._idx]
            if len(idxs) == 2 and idxs[0] != idxs[1]:
                conf = float(h.get("metrics", {}).get("confidence", 0.0))
                key = frozenset(idxs)
                edges[key] = max(edges.get(key, 0.0), conf)
        return edges

    def recovered_adjacency(self, *, min_confidence: float = 0.0) -> np.ndarray:
        """Symmetric (N, N) recovered adjacency: confidence where above threshold."""
        n = len(self.node_names)
        A = np.zeros((n, n), dtype=np.float64)
        for key, conf in self.recovered_edges().items():
            if conf >= min_confidence:
                i, j = tuple(key)
                A[i, j] = A[j, i] = conf
        return A

    def mean_confidence(self, pairs: list[tuple[int, int]]) -> float:
        """Mean recovered confidence over a set of node pairs (absent pair = 0)."""
        edges = self.recovered_edges()
        if not pairs:
            return 0.0
        return float(np.mean([edges.get(frozenset(p), 0.0) for p in pairs]))
