"""OptimizerCompatible — the interface scarcity.meta wiring drives.

The CohortModelOptimizer must satisfy this so MetaScheduler / MetaPacketValidator
/ rollback machinery from scarcity.meta drive it unmodified (docs/REUSE_MAP.md §4).
It mirrors the orchestration shape of scarcity.meta.OnlineReptileOptimizer:
apply(updates) → rollback() → structured-prior emission. "domain" in scarcity maps
to "patient" (or "disease head") here.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from .priors import StructuredPrior


@runtime_checkable
class OptimizerCompatible(Protocol):
    """Structural protocol — any object with these methods is drop-in for the
    scarcity.meta call sites. Deliberately minimal; concrete optimizers add more."""

    def apply(self, updates: Mapping[str, float]) -> None:
        """Fold aggregated per-key updates into the maintained prior."""
        ...

    def rollback(self) -> None:
        """Revert the last `apply` (performance-degradation guard)."""
        ...

    def emit_prior(self) -> StructuredPrior:
        """Emit the current maintained prior as a StructuredPrior (the
        warm-start handed to a data-poor patient)."""
        ...
