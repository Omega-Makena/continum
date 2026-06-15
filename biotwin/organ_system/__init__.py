"""biotwin organ_system — organs coupled by circulation and endocrine signalling.

An organ system is several organs regulated as a whole through shared circulating
pools and feedback. The representative is glucose-insulin homeostasis (the metabolic
system); other systems (cardiovascular, neuromuscular) follow the same pattern of
organs-as-fluxes into shared compartments.
"""

from .metabolic import (
    MetabolicParams,
    MetabolicState,
    MetabolicSystem,
    MetabolicTrajectory,
)
from .neuromuscular import (
    NeuromuscularParams,
    NeuromuscularSystem,
    NeuromuscularTrajectory,
)

__all__ = [
    "MetabolicSystem",
    "MetabolicParams",
    "MetabolicState",
    "MetabolicTrajectory",
    "NeuromuscularSystem",
    "NeuromuscularParams",
    "NeuromuscularTrajectory",
]
