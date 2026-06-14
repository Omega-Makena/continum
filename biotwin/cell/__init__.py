"""biotwin cell — cellular simulation, the foundation we build up from.

Cells are the fundamental unit: intracellular GRN dynamics + division / death /
differentiation in a fixed-capacity masked JAX population. Tissue and organ scales
emerge from populations of these cells (blueprint/morphological_dynamics.md).
"""

from .grn import cell_type, lateral_signal, neighbour_signal, toggle_drift
from .population import CellPopulationModel, CellTrajectory
from .state import (
    FATE_A,
    FATE_B,
    PROGENITOR,
    CellParams,
    CellState,
    seed_population,
)

__all__ = [
    "CellState",
    "CellParams",
    "seed_population",
    "PROGENITOR",
    "FATE_A",
    "FATE_B",
    "toggle_drift",
    "lateral_signal",
    "neighbour_signal",
    "cell_type",
    "CellPopulationModel",
    "CellTrajectory",
]
