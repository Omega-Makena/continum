"""Biological-scale taxonomy.

Six nested scales (docs/ARCHITECTURE.md "Biological-Scale Hierarchy"). Each has a
characteristic timescale; the dynamics-core SDE is stiff because subcellular (ms)
events couple to organism-scale (years) degeneration.
"""

from __future__ import annotations

from enum import Enum


class BiologicalScale(str, Enum):
    """A nested biological scale with its characteristic timescale.

    `str` mixin so values serialise straight to JSON and compare to plain strings
    (the EmbeddingArtifact JSON sidecar stores the scale as a string).
    """

    SUBCELLULAR = "subcellular"
    CELLULAR = "cellular"
    TISSUE = "tissue"
    ORGAN = "organ"
    SYSTEM = "system"
    ORGANISM = "organism"

    @property
    def characteristic_seconds(self) -> float:
        """Order-of-magnitude timescale, in seconds, used to seed solver step
        sizes and the per-scale assimilation token bucket
        (blueprint/assimilation_and_counterfactual.md §1)."""
        return {
            BiologicalScale.SUBCELLULAR: 1e-3,        # ~ milliseconds
            BiologicalScale.CELLULAR: 60.0,           # ~ minutes
            BiologicalScale.TISSUE: 3.6e3,            # ~ hours
            BiologicalScale.ORGAN: 8.64e4,            # ~ days
            BiologicalScale.SYSTEM: 6.048e5,          # ~ weeks
            BiologicalScale.ORGANISM: 3.156e7,        # ~ years
        }[self]

    @property
    def order(self) -> int:
        """0 (fastest, subcellular) … 5 (slowest, organism). Adjacent scales
        (|order difference| == 1) are the ones coupled by ScaleCouplingOperator."""
        return _ORDER[self]

    def is_adjacent(self, other: "BiologicalScale") -> bool:
        return abs(self.order - other.order) == 1

    @classmethod
    def ordered(cls) -> list["BiologicalScale"]:
        """Fast → slow."""
        return sorted(cls, key=lambda s: s.order)


_ORDER: dict[BiologicalScale, int] = {
    BiologicalScale.SUBCELLULAR: 0,
    BiologicalScale.CELLULAR: 1,
    BiologicalScale.TISSUE: 2,
    BiologicalScale.ORGAN: 3,
    BiologicalScale.SYSTEM: 4,
    BiologicalScale.ORGANISM: 5,
}
