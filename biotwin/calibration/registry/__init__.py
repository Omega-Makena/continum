"""Parameter registry — units/source/range-enforced store of model magnitudes."""

from .parameter_record import (
    ParameterRecord,
    PosteriorEstimate,
    PriorSpec,
    SourceTier,
)
from .registry import ParameterRegistry, PlausibilityViolation

__all__ = [
    "ParameterRecord",
    "PosteriorEstimate",
    "PriorSpec",
    "SourceTier",
    "ParameterRegistry",
    "PlausibilityViolation",
]
