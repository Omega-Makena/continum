"""biotwin organism — whole-body integration of the organ systems.

The top of the biological hierarchy. The systems are coupled through global
circulating state into one body, and the organism state maps to the twin's
PatientState contract — connecting the simulation substrate to the twin layers.
"""

from .body import (
    OrganismModel,
    OrganismParams,
    OrganismState,
    OrganismTrajectory,
    to_patient_state,
)

__all__ = [
    "OrganismModel",
    "OrganismParams",
    "OrganismState",
    "OrganismTrajectory",
    "to_patient_state",
]
