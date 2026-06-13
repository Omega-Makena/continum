"""Structured biology version.

A single `version` string hides four independently-changing axes
(blueprint/version_migration.md §1). `BiologyVersion` makes the axis explicit so
the migration policy can key off *which* axis moved:

  - code:      refactors / bugfixes — usually no posterior effect.
  - params:    recalibrated magnitudes — posterior re-derivable by replay.
  - kg:        knowledge-graph topology — couplings change.
  - substrate: latent basis / equation form — posteriors not dim-comparable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class VersionAxis(str, Enum):
    CODE = "code"
    PARAMS = "params"
    KG = "kg"
    SUBSTRATE = "substrate"


@dataclass(frozen=True)
class BiologyVersion:
    """Immutable 4-axis version stamp carried by every artifact and posterior.

    Each field is an opaque identifier (semver, git sha, content hash — the
    contract only requires equality comparison, not ordering).
    """

    code: str = "0.0.0"
    params: str = "0.0.0"
    kg: str = "0.0.0"
    substrate: str = "0.0.0"

    def changed_axes(self, other: "BiologyVersion") -> frozenset[VersionAxis]:
        """Axes that differ between `self` and `other`. Empty == identical."""
        diff = set()
        if self.code != other.code:
            diff.add(VersionAxis.CODE)
        if self.params != other.params:
            diff.add(VersionAxis.PARAMS)
        if self.kg != other.kg:
            diff.add(VersionAxis.KG)
        if self.substrate != other.substrate:
            diff.add(VersionAxis.SUBSTRATE)
        return frozenset(diff)

    def requires_replay(self, other: "BiologyVersion") -> bool:
        """True if migrating a posterior produced under `other` to `self` needs
        re-derivation (params/kg/substrate moved); code-only changes do not."""
        return bool(self.changed_axes(other) - {VersionAxis.CODE})

    def is_dim_compatible(self, other: "BiologyVersion") -> bool:
        """False if the substrate/basis changed — posteriors are then not
        comparable dimension-for-dimension and must be replayed or projected
        with inflated uncertainty (version_migration.md §2)."""
        return self.substrate == other.substrate

    def as_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any]) -> "BiologyVersion":
        return cls(
            code=str(m.get("code", "0.0.0")),
            params=str(m.get("params", "0.0.0")),
            kg=str(m.get("kg", "0.0.0")),
            substrate=str(m.get("substrate", "0.0.0")),
        )
