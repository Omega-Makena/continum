"""biotwin core contracts — the stable interfaces shared across both processes.

These dataclasses are the system's load-bearing API. Per project convention, do
not change field names without updating all consumers; the EmbeddingArtifact
on-disk schema in particular is the most change-controlled object (it gates
version-migration replay).
"""

from .embedding_artifact import EmbeddingArtifact
from .optimizer import OptimizerCompatible
from .patient_state import AbsorbingState, PatientState, ScaleState
from .priors import PriorSource, StructuredPrior
from .scales import BiologicalScale
from .signals import LatentUpdate, SurpriseSignal, SurpriseType
from .version import BiologyVersion, VersionAxis

__all__ = [
    "EmbeddingArtifact",
    "OptimizerCompatible",
    "AbsorbingState",
    "PatientState",
    "ScaleState",
    "PriorSource",
    "StructuredPrior",
    "BiologicalScale",
    "LatentUpdate",
    "SurpriseSignal",
    "SurpriseType",
    "BiologyVersion",
    "VersionAxis",
]
