"""PatientState — the multi-scale latent posterior the dynamics core maintains.

Holds one `ScaleState` per biological scale plus the competing-risks / absorbing
status (dynamics_core.md §4). Updates are functional: `apply_update` returns a new
PatientState, which keeps rollback (meta optimizer) and version-migration replay
clean — the slow process is event-driven, so the copy cost is irrelevant.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .scales import BiologicalScale
from .signals import LatentUpdate
from .version import BiologyVersion


class AbsorbingState(str, Enum):
    """Living-dynamic vs the competing-risk absorbing states. Forecasts are
    always conditional on ALIVE_DYNAMIC plus the absorbing-event probabilities."""

    ALIVE_DYNAMIC = "alive_dynamic"
    DEATH = "death"
    ORGAN_FAILURE = "organ_failure"
    DURABLE_REMISSION = "durable_remission"  # sticky, not truly terminal
    LOST_TO_FOLLOWUP = "lost_to_followup"    # informative (MNAR), not neutral

    @property
    def is_terminal(self) -> bool:
        return self in (AbsorbingState.DEATH, AbsorbingState.ORGAN_FAILURE)


@dataclass
class ScaleState:
    """Diagonal-Gaussian posterior for one scale's latent vector."""

    mean: np.ndarray                  # (d,)
    cov_diag: np.ndarray              # (d,), variance per dim
    names: list[str]
    data_driven_mask: np.ndarray | None = None  # (d,) bool; None == all prior-driven

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=np.float64).reshape(-1)
        d = self.mean.shape[0]
        self.cov_diag = np.asarray(self.cov_diag, dtype=np.float64).reshape(-1)
        if self.cov_diag.shape[0] != d:
            raise ValueError("cov_diag length != mean")
        if np.any(self.cov_diag < 0):
            raise ValueError("cov_diag (variance) must be non-negative")
        if len(self.names) != d:
            raise ValueError(f"names ({len(self.names)}) != mean ({d})")
        if self.data_driven_mask is None:
            self.data_driven_mask = np.zeros(d, dtype=bool)
        else:
            self.data_driven_mask = np.asarray(self.data_driven_mask).reshape(-1).astype(bool)
            if self.data_driven_mask.shape[0] != d:
                raise ValueError("data_driven_mask length != mean")

    @property
    def dim(self) -> int:
        return self.mean.shape[0]


@dataclass
class PatientState:
    """The patient posterior across scales, at a point in time."""

    patient_id: str
    scales: dict[BiologicalScale, ScaleState]
    version: BiologyVersion
    timestamp: float
    status: AbsorbingState = AbsorbingState.ALIVE_DYNAMIC
    # P(absorbing event) over the current horizon, filled by the survival head.
    absorbing_hazards: dict[AbsorbingState, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.timestamp = float(self.timestamp)
        if not isinstance(self.status, AbsorbingState):
            self.status = AbsorbingState(self.status)
        # normalise scale keys to the enum
        norm: dict[BiologicalScale, ScaleState] = {}
        for k, v in self.scales.items():
            norm[k if isinstance(k, BiologicalScale) else BiologicalScale(k)] = v
        self.scales = norm

    @property
    def total_dim(self) -> int:
        return sum(s.dim for s in self.scales.values())

    def data_driven_fraction(self) -> float:
        """Across all scales — the headline 'how much of this twin is the patient
        vs the prior' number surfaced to governance/UI (A16)."""
        total = self.total_dim
        if total == 0:
            return 0.0
        driven = sum(int(s.data_driven_mask.sum()) for s in self.scales.values())
        return driven / total

    def apply_update(self, update: LatentUpdate) -> "PatientState":
        """Return a new PatientState with `update` folded into the named scale."""
        if update.patient_id != self.patient_id:
            raise ValueError(
                f"update for {update.patient_id} applied to {self.patient_id}"
            )
        if update.scale not in self.scales:
            raise KeyError(f"scale {update.scale} not present in patient state")
        old = self.scales[update.scale]
        if update.delta_mean.shape[0] != old.dim:
            raise ValueError(
                f"update dim {update.delta_mean.shape[0]} != scale dim {old.dim}"
            )
        new_scale = ScaleState(
            mean=old.mean + update.delta_mean,
            cov_diag=update.new_cov_diag.copy(),
            names=list(old.names),
            data_driven_mask=old.data_driven_mask | update.data_driven_mask,
        )
        new_scales = dict(self.scales)
        new_scales[update.scale] = new_scale
        return PatientState(
            patient_id=self.patient_id,
            scales=new_scales,
            version=self.version,
            timestamp=update.timestamp,
            status=self.status,
            absorbing_hazards=copy.deepcopy(self.absorbing_hazards),
        )
