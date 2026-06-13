"""Morphological network layer — coevolving hybrid spatial-graph.

The primary, recoverable substrate (blueprint/morphological_dynamics.md, A19):
topology + geometry evolve while per-node kinetics run on the graph. Built over
scarcity's graph machinery in spirit (HypergraphStore for persisted state, Tier-2
relational operators for graph transport); the JAX dynamics here are biotwin-new.
"""

from .dynamics import MorphologyModel, MorphTrajectory
from .graph import (
    MorphParams,
    MorphState,
    algebraic_connectivity,
    complete_graph,
    edge_count,
    mean_degree,
    ring_graph,
    total_weight,
    weighted_degree,
)

__all__ = [
    "MorphologyModel",
    "MorphTrajectory",
    "MorphParams",
    "MorphState",
    "ring_graph",
    "complete_graph",
    "edge_count",
    "total_weight",
    "mean_degree",
    "weighted_degree",
    "algebraic_connectivity",
]
