"""biotwin cell — comprehensive single-cell simulation (the foundation).

Cells are the fundamental unit, simulated with a configurable gene-regulatory
network, metabolism, a checkpointed cell cycle with growth, a full behavioural
state machine (proliferation/quiescence/senescence/apoptosis/necrosis),
juxtacrine + paracrine signalling, and mechanics — all in one jitted population
scan. Tissue and organ scales build up from this (blueprint/cellular_dynamics.md).
"""

from .grn import (
    PROGENITOR,
    GRNSpec,
    cell_fate,
    grn_drift,
    multi_fate,
    toggle_switch,
)
from .population import CellPopulationModel, CellTrajectory, cell_step
from .signalling import neighbour_inhibition, paracrine_field, receptor_response
from .state import CellParams, CellState, seed_population
from .statemachine import (
    APOPTOTIC,
    NECROTIC,
    PROLIFERATING,
    QUIESCENT,
    SENESCENT,
    is_dying,
    is_proliferating,
    update_cstate,
)

__all__ = [
    # state
    "CellState",
    "CellParams",
    "seed_population",
    # GRN
    "GRNSpec",
    "grn_drift",
    "cell_fate",
    "toggle_switch",
    "multi_fate",
    "PROGENITOR",
    # signalling
    "neighbour_inhibition",
    "paracrine_field",
    "receptor_response",
    # state machine
    "PROLIFERATING",
    "QUIESCENT",
    "SENESCENT",
    "APOPTOTIC",
    "NECROTIC",
    "update_cstate",
    "is_proliferating",
    "is_dying",
    # population
    "CellPopulationModel",
    "CellTrajectory",
    "cell_step",
]
