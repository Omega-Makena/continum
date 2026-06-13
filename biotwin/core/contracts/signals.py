"""SurpriseSignal and LatentUpdate — the assimilation event contracts.

A SurpriseSignal is what fires (after QC/OOD gating) to request an assimilation;
a LatentUpdate is the resulting change applied to the PatientState. Keeping these
as explicit, serialisable records is what makes every posterior change auditable
(clinical_governance.md §6).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from .scales import BiologicalScale


class SurpriseType(str, Enum):
    INNOVATION = "innovation"            # ||obs - prediction|| / expected_noise
    PREDICTION_ERROR = "prediction_error"  # forward-rollout RMSE on held-out window
    KL_DIVERGENCE = "kl_divergence"      # KL(posterior || prior), nats
    COLD_START_CADENCE = "cold_start_cadence"  # fixed cadence fallback at N=1


@dataclass
class SurpriseSignal:
    """Model-discrepancy signal. `fired` is the gating decision; `value` and
    `threshold` are kept for the audit log and for threshold recalibration
    (OPEN_QUESTIONS #9)."""

    patient_id: str
    scale: BiologicalScale
    surprise_type: SurpriseType
    value: float
    threshold: float
    fired: bool
    timestamp: float
    source_artifact_hash: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.scale, BiologicalScale):
            self.scale = BiologicalScale(self.scale)
        if not isinstance(self.surprise_type, SurpriseType):
            self.surprise_type = SurpriseType(self.surprise_type)
        self.value = float(self.value)
        self.threshold = float(self.threshold)
        self.fired = bool(self.fired)
        self.timestamp = float(self.timestamp)


@dataclass
class LatentUpdate:
    """A change to one scale's latent state, produced by a FilterStep.

    `delta_mean` / `new_cov_diag` are the posterior update. `data_driven_mask`
    records which dimensions the *data* moved vs which stayed prior-driven — the
    provenance the IdentifiabilityChecker tags and the UI renders (A16).
    """

    patient_id: str
    scale: BiologicalScale
    delta_mean: np.ndarray            # shape (d_scale,)
    new_cov_diag: np.ndarray          # shape (d_scale,), posterior variance
    data_driven_mask: np.ndarray      # shape (d_scale,), bool
    timestamp: float
    triggered_by: SurpriseSignal | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.scale, BiologicalScale):
            self.scale = BiologicalScale(self.scale)
        self.delta_mean = np.asarray(self.delta_mean, dtype=np.float64).reshape(-1)
        d = self.delta_mean.shape[0]
        self.new_cov_diag = np.asarray(self.new_cov_diag, dtype=np.float64).reshape(-1)
        if self.new_cov_diag.shape[0] != d:
            raise ValueError("new_cov_diag length != delta_mean")
        if np.any(self.new_cov_diag < 0):
            raise ValueError("new_cov_diag (variance) must be non-negative")
        self.data_driven_mask = np.asarray(self.data_driven_mask).reshape(-1).astype(bool)
        if self.data_driven_mask.shape[0] != d:
            raise ValueError("data_driven_mask length != delta_mean")
        self.timestamp = float(self.timestamp)

    @property
    def data_driven_fraction(self) -> float:
        return float(self.data_driven_mask.mean())
